// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module adaptive_loop_policy; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic adaptive per-token loop-depth / mode policy
// prototype (R358).
//
// Purely CLASSICAL CPU arithmetic. There is no quantum algorithm, no quantum
// speedup claim, no random sampling, no wall clock, no llama/ggml dependency
// and no fabricated model-quality claim. A test fixture is SYNTHETIC and is not
// a live model measurement. This module has no production call path.
//
// What it does
// ------------
// Given per-token / per-row calibration features produced upstream (residual
// norm, residual decay, contraction / oscillation / entropy / margin /
// confidence estimates, a prior loop depth + mode from a previous decision
// bank, an optional independent verification signal and optional per-row
// evaluation / byte budgets) it chooses, deterministically:
//
//   * a loop depth in [1, 8] (clamped by the policy config), and
//   * a loop mode: Banach (mode 1), Heun/RK2 midpoint (mode 2), accelerated
//     fixed point / heavy-ball (mode 3) or RK4-lite (mode 4),
//
// composing the signals into one bounded urgency score ("need") and applying
// hysteresis around the banked prior decision so the depth/mode does not
// chatter between adjacent tokens or between successive calls.
//
// Budgets
// -------
// The batch has a total core-evaluation budget and a total byte budget
// (bytes_per_eval per core evaluation). Every row may additionally carry a
// per-row evaluation cap and a per-row byte cap. The allocator:
//   1. gives every row one baseline core evaluation in row order while the
//      batch budgets allow it,
//   2. hands out the remaining budget greedily by predicted absolute residual
//      improvement per evaluation (ties: urgency, then row index), only when
//      the evaluation actually improves that row's plan,
//   3. never exceeds the batch or per-row caps. A row that cannot afford even
//      one evaluation is typed NODATA (never silently dropped): its safe plan
//      is depth 1 / Banach with 0 allocated evaluations.
//
// Typed absence / refusal (never a zero, guess or pass)
// ----------------------------------------------------
//   Ok                      -> "OK:policy"
//   NoDataInvalidConfig     -> "NODATA:invalid-config"
//   NoDataEmpty             -> "NODATA:empty"
//   NoDataNonFinite         -> "NODATA:non-finite"
//   NoDataBudgetExhausted   -> "NODATA:budget-exhausted"
//   NoDataRowBudgetExhausted-> "NODATA:row-budget-exhausted"
//   RedDivergence           -> "RED:divergence-detected"
//   RedNonContractive       -> "RED:non-contractive"
//
// A diverging or non-contractive row falls back fail-closed to depth 1 /
// Banach (one safe evaluation) and keeps its RED status; the batch status is
// the most severe row status (RED > NODATA > OK), with the first offending row
// named in the reason.
//
// Matched controls (same inputs, same budgets)
// -------------------------------------------
//   * decide_legacy_heuristic - reproduces the shipped
//     loop::decide_adaptive_depth() depth heuristic (entropy / margin /
//     flatness), with flatness proxied by (1 - confidence).
//   * decide_uniform         - one fixed loop count and one fixed mode for all
//     rows (largest depth that fits the budget).
//   * decide_entropy_only    - depth from entropy alone.
//   * decide_random          - deterministic LCG depth/mode (seeded; not a
//     statistical claim).
//   * decide_static_mode     - the adaptive depth policy with a fixed mode.
//   * decide_oracle          - reference upper bound that may use the optional
//     fixture-only reference_gain ground truth; the policy itself never reads
//     it. An adaptive result is never claimed to beat this reference.
//
// Every batch decision carries a canonical JSON receipt (fixed key order,
// deterministic number formatting, null for non-finite values) and its
// FIPS 180-4 SHA-256. verify_receipt() recomputes both and detects tamper.
//
// Seams for wiring (not production call paths): looped_transformer LoopConfig
// mode/n_loops/alpha pass semantics; llama-context loop env/config and
// adaptive depth per-token hints; server adaptive-depth request handling;
// runtime_profiles loop.* validation (loop_adaptive_depth, loop_n_loops,
// loop_mode) and the implicit_loop_solver mode controls.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace adaptive_loop_policy {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr int32_t kMinDepth = 1;
inline constexpr int32_t kMaxDepth = 8;
inline constexpr int32_t kMaxRows = 256;
inline constexpr int32_t kMaxCoreEvaluationsPerStep = 4;
inline constexpr int64_t kHardMaxEvalBudget = 1000000;
inline constexpr int64_t kHardMaxByteBudget = 1000000000;
inline constexpr double kHardMaxResidual = 1e12;
inline constexpr int32_t kMaxEvidenceLabel = 64;

inline constexpr double kNotAvailable = std::numeric_limits<double>::quiet_NaN();

// "classical-cpu-deterministic" (contains no quantum claim).
const char * execution_class() noexcept;
// Honest scope statement: classical CPU control logic, no quantum/speedup.
const char * claim() noexcept;
// Prototype scope: synthetic fixtures, no live-model accuracy claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NoDataInvalidConfig = -1,
    NoDataEmpty = -2,
    NoDataNonFinite = -3,
    NoDataBudgetExhausted = -4,
    NoDataRowBudgetExhausted = -5,
    RedDivergence = -6,
    RedNonContractive = -7,
};

// Typed stable reason string ("OK:...", "NODATA:...", "RED:...").
const char * status_reason(Status status) noexcept;
bool status_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// ---------------------------------------------------------------------------
// Loop modes (numeric values match cyber_llama::loop::LoopMode)
// ---------------------------------------------------------------------------

enum class Mode : int32_t {
    Banach = 1,      // ANCHORED_BANACH_CORE
    Heun = 2,        // HEUN_RK2_MIDPOINT
    Accelerated = 3, // ACCELERATED_FIXED_POINT
    Rk4Lite = 4,     // RK4_RESIDUAL (4 stages; "lite" policy-side choice)
};

const char * mode_name(Mode mode) noexcept;
bool mode_valid(int32_t mode) noexcept;
// 1..4 map directly; 0 (OFF) or anything invalid maps to Banach (safe default).
Mode mode_from_looped_transformer(int32_t mode) noexcept;
int32_t mode_to_looped_transformer(Mode mode) noexcept;
// Banach 1, Heun 2, Accelerated 1, RK4-lite 4.
int32_t mode_core_evaluations(Mode mode) noexcept;

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

// Per-token / per-row calibration features. All signal values are supplied by
// the caller; none is a live-model measurement in this prototype.
struct TokenFeatures {
    // Residual norm of the current iterate (>= 0).
    double residual = 0.0;
    // Per-step residual decay factor (0 = immediate, 1 = no progress, > 1
    // growth). Values above the divergence threshold are typed RED.
    double residual_decay = 1.0;
    // Contraction estimate of the loop operator (0..~1; > 1 non-contractive).
    double contraction = 1.0;
    // Consecutive-residual cosine misalignment score in [0, 1].
    double oscillation = 0.0;
    // Normalised predictive entropy in [0, 1] (lower = more confident).
    double entropy = 0.0;
    // Normalised top1-top2 margin in [0, 1] (higher = more confident).
    double margin = 0.0;
    // Calibrated confidence in [0, 1].
    double confidence = 0.0;
    // Optional independent verification agreement in [0, 1]. Ignored unless
    // verification_present is true (typed absence, never a fake zero).
    double verification = 0.0;
    bool verification_present = false;
    // Banked prior decision for hysteresis: 0 = no prior, else [1, 8] / [1, 4].
    int32_t prior_loops = 0;
    int32_t prior_mode = 0;
    // Per-row caps in core evaluations / bytes; 0 = no row cap.
    int64_t row_budget = 0;
    int64_t row_byte_budget = 0;
    // Fixture-only ground truth for the oracle control. The policy never reads
    // it. NaN (default) or a non-positive value means absent.
    double reference_gain = kNotAvailable;
};

// Validate finite/range contracts. reason (optional) receives "OK" or a typed
// "NODATA:..." token.
bool features_valid(const TokenFeatures & features, std::string * reason = nullptr);
// Defensive clamp of the bounded signals; never repairs non-finite core fields.
TokenFeatures sanitize_features(const TokenFeatures & features);

// ---------------------------------------------------------------------------
// Policy configuration
// ---------------------------------------------------------------------------

struct PolicyConfig {
    int32_t min_depth = 1;
    int32_t max_depth = 8;
    int64_t eval_budget = 128; // total core evaluations for the batch
    int64_t byte_budget = 128 * 4096;
    int64_t bytes_per_eval = 4096;
    double target_residual = 1e-2; // > 0; only used for proxy estimates
    // Hysteresis dead band around the banked prior decision: increase only
    // when need >= hysteresis_increase, decrease only when need <=
    // hysteresis_decrease, otherwise keep the prior.
    double hysteresis_increase = 0.45;
    double hysteresis_decrease = 0.20;
    // Matched-control settings.
    int32_t fixed_depth = 2;
    int32_t fixed_mode = 1;
    uint64_t random_seed = 0x9e3779b97f4a7c15ull;
    // Mode availability.
    bool allow_heun = true;
    bool allow_accelerated = true;
    bool allow_rk4_lite = true;
    bool prefer_rk4_on_uncertain = true;
    // Provenance label copied into the receipt. Prototype fixtures use
    // "SYNTHETIC"; the policy never infers provenance.
    std::string evidence_label = "SYNTHETIC";
};

PolicyConfig default_config();
// Explicit, documented clamping into the valid ranges.
PolicyConfig sanitize_config(const PolicyConfig & config);
bool config_valid(const PolicyConfig & config) noexcept;
// "OK" or a typed "NODATA:invalid-config:<field>" reason.
const char * config_reason(const PolicyConfig & config) noexcept;

// ---------------------------------------------------------------------------
// Decisions
// ---------------------------------------------------------------------------

struct TokenDecision {
    int32_t row = 0;
    Status status = Status::Ok;
    std::string reason = "OK:policy";
    Mode mode = Mode::Banach;
    int32_t looped_transformer_mode = 1;
    int32_t depth = 1;           // safe plan depth (1 even when unallocated)
    int32_t core_evaluations = 0; // actually allocated evaluations
    int64_t bytes = 0;
    int32_t prior_depth = 0;
    int32_t prior_mode = 0;
    double need = 0.0;          // bounded urgency in [0, 1]
    double predicted_gain = 0.0; // effective Banach-equivalent passes (proxy)
    // Proxy residual after the chosen plan (residual * decay^gain); NaN when
    // no finite residual is available. Never a model-quality claim.
    double predicted_residual = kNotAvailable;
    bool hysteresis_adjusted = false;
    bool fallback = false;
    bool oscillatory = false;
    bool allocated = false;
    int64_t row_budget = 0;
    int64_t row_byte_budget = 0;
};

struct BatchDecision {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    std::string evidence_label = "SYNTHETIC";
    PolicyConfig config;
    std::vector<TokenDecision> rows;
    int64_t eval_budget = 0;
    int64_t byte_budget = 0;
    int64_t evaluations_used = 0;
    int64_t bytes_used = 0;
    int64_t evaluations_remaining = 0;
    int64_t bytes_remaining = 0;
    bool budget_respected = true;
    int32_t rows_total = 0;
    int32_t rows_ok = 0;
    int32_t rows_fallback = 0;
    int32_t rows_red = 0;
    int32_t rows_nodata = 0;
    double mean_depth = 0.0;
    int32_t max_depth = 0;
    double mean_predicted_residual = kNotAvailable;
    std::vector<int32_t> depth_histogram; // size kMaxDepth + 1, index = depth
    std::vector<int32_t> mode_histogram;  // size 5, index = looped mode
    // Histograms describe each row's returned plan, including the safe
    // depth-1 / Banach plan of an unallocated row; `allocated` distinguishes
    // executed plans from safe fallbacks.
    std::string canonical_json;
    std::string receipt_sha256;
};

// Bounded urgency in [0, 1] composed from the calibration features (documented
// fixed weights; the verification term is renormalised when absent).
double need_score(const TokenFeatures & features, const PolicyConfig & config) noexcept;
// Deterministic mode rule (oscillation -> Heun, well-conditioned high-need ->
// Accelerated, uncertain unverified -> RK4-lite, else Banach) with dead-band
// hysteresis toward the banked prior mode.
Mode choose_mode(const TokenFeatures & features, const PolicyConfig & config,
                 double need, int64_t cost_cap) noexcept;
// Depth from need with dead-band hysteresis toward the banked prior depth.
int32_t choose_depth(const TokenFeatures & features, const PolicyConfig & config,
                     double need, bool * hysteresis_adjusted = nullptr) noexcept;

// Decide one token with an explicit evaluation allowance (for tests/wiring).
TokenDecision decide_token(const TokenFeatures & features,
                           const PolicyConfig & config,
                           int64_t allowance);

// Main entry: validate config + rows, choose per-row depth/mode with
// hysteresis, allocate the batch / per-row evaluation and byte budgets, and
// seal the canonical receipt.
BatchDecision decide_batch(const std::vector<TokenFeatures> & rows,
                           const PolicyConfig & config);

// ---------------------------------------------------------------------------
// Banked runtime priors (composition across calls)
// ---------------------------------------------------------------------------

struct BankedPrior {
    int32_t prior_loops = 0;
    int32_t prior_mode = 0;
};

// Extract per-row banked priors from a previous decision (rows align by index).
std::vector<BankedPrior> bank_priors(const BatchDecision & decision);
// Install banked priors into the next call's features (index-aligned; missing
// entries are left untouched).
void apply_bank(std::vector<TokenFeatures> & rows,
                const std::vector<BankedPrior> & bank);

// ---------------------------------------------------------------------------
// Matched controls
// ---------------------------------------------------------------------------

// Faithful reproduction of loop::decide_adaptive_depth()'s depth formula.
int32_t legacy_decide_adaptive_depth(double prev_entropy,
                                     double prev_flatness,
                                     double prev_margin,
                                     int32_t min_loops,
                                     int32_t max_loops) noexcept;

// One fixed loop count and mode for every row (fits the budget or fails typed).
BatchDecision decide_uniform(const std::vector<TokenFeatures> & rows,
                             const PolicyConfig & config,
                             int32_t fixed_depth,
                             int32_t fixed_mode);
// Depth from entropy alone, Banach mode.
BatchDecision decide_entropy_only(const std::vector<TokenFeatures> & rows,
                                  const PolicyConfig & config);
// Deterministic LCG depth/mode control (seeded; not a statistical claim).
BatchDecision decide_random(const std::vector<TokenFeatures> & rows,
                            const PolicyConfig & config);
// Shipped heuristic depth router (flatness proxied by 1 - confidence), Banach.
BatchDecision decide_legacy_heuristic(const std::vector<TokenFeatures> & rows,
                                     const PolicyConfig & config);
// Adaptive depth policy with a fixed mode (config.fixed_mode).
BatchDecision decide_static_mode(const std::vector<TokenFeatures> & rows,
                                 const PolicyConfig & config);
// Reference upper bound; may use features.reference_gain (fixture-only truth).
BatchDecision decide_oracle(const std::vector<TokenFeatures> & rows,
                            const PolicyConfig & config);

// Shared SYNTHETIC reference residual model used only by the oracle control and
// by test fixtures to score every control identically. The adaptive policy
// never reads it. Multiplicative log-reduction per effective pass:
//   Banach (1 - 0.6*oscillation), Heun 1.35, Accelerated 1.2, RK4-lite 1.5,
// scaled by reference_gain when it is finite and positive. Residual is
// residual * pow(residual_decay, gain) (NaN when inputs are non-finite).
double reference_model_gain(const TokenFeatures & features, Mode mode,
                            int32_t depth) noexcept;
double reference_model_residual(const TokenFeatures & features, Mode mode,
                                int32_t depth) noexcept;

// ---------------------------------------------------------------------------
// Canonical receipt
// ---------------------------------------------------------------------------

// Lowercase 64-character SHA-256 hex digest (self-contained FIPS 180-4).
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

std::string canonical_json(const BatchDecision & decision);
std::string receipt_sha256(const BatchDecision & decision);
// Recomputes canonical JSON and SHA-256 and compares; catches tamper.
bool verify_receipt(const BatchDecision & decision) noexcept;

} // namespace adaptive_loop_policy
} // namespace cyber_llama
