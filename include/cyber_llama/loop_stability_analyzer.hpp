#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic loop convergence/stability analyzer and
// mode/parameter recommender prototype (R320).
//
// Purely CLASSICAL CPU arithmetic. There is no quantum algorithm, no quantum
// speedup claim, no random sampling, no wall clock, no llama/ggml dependency
// and no fabricated model-quality claim. Every metric below is an ESTIMATE
// computed from supplied calibration traces and/or deterministic operator
// probes; a test fixture is SYNTHETIC and is not a live model measurement.
//
// Input: calibration traces of a fixed-point loop operator
//     r_k = F(h_k) - h_k,      h* = F(h*)
// supplied as (h_k, F(h_k)) pairs, optionally grouped into contiguous token
// rows or layer slices, and/or a callable deterministic operator F with an
// initial state h0. Traces are consumed in a streaming fashion: only O(dim)
// state plus bounded per-row/per-element accumulators are retained. Operator
// probing is bounded by an explicit evaluation budget.
//
// Analyzer estimates (all proxies, never declared exact):
//   * residual decay rate and contraction factor (geometric mean / median of
//     consecutive residual-norm ratios);
//   * spectral radius estimate (dense finite-difference Jacobian power
//     iteration when the operator is callable and dim <= 16; otherwise the
//     residual decay factor as a trace proxy);
//   * conditioning proxy (condition number of I-J from a dense Jacobian when
//     available; otherwise spectral-gap dispersion across element/row decay
//     rates);
//   * local Lipschitz proxy (max secant ratio ||dF||/||dh|| along the trace;
//     dense spectral norm ||J||_2 or directional probe when callable);
//   * oscillation flag (mean consecutive residual cosine alignment below the
//     configured floor), divergence flag (sustained growth / magnitude cap),
//     picard consistency, steps to target and per-row convergence.
//
// Typed absence/refusal (never a zero, guess or pass):
//   NoDataTooFewIterations -> "NODATA:too-few-iterations"
//   NoDataNonFinite        -> "NODATA:non-finite"
//   NoDataDegenerate       -> "NODATA:degenerate-trace"
//   NoDataInvalidConfig    -> "NODATA:invalid-config"
//   NoDataEmpty            -> "NODATA:empty-trace"
//   NoDataOperatorError    -> "NODATA:operator-error"
//   NoDataBudgetExhausted  -> "NODATA:budget-exhausted"
//   RedDivergence          -> "RED:divergence-detected"
//
// Recommender: given an analysis and an evaluation budget, deterministic
// bounded grid search over shipped looped-transformer modes (0 OFF, 1
// ANCHORED_BANACH_CORE, 2 HEUN_RK2_MIDPOINT, 3 ACCELERATED_FIXED_POINT /
// Nesterov-style velocity, 4 RK4_RESIDUAL explicit classical RK4 with four
// core evaluations per pass) and optionally the future implicit Anderson mode
// (requires graph change; gated by RecommendConfig::allow_graph_change). It
// predicts residual evolution with a linear eigen-mode surrogate (clearly
// labelled prediction_basis; RK4 uses its fourth-order stability polynomial),
// chooses the cheapest plan reaching the target under budget (or the best
// residual if no plan reaches it), recommends alpha_0 / decay_gamma /
// schedule / memory / thresholds, and provides per-row loop hints for
// heterogeneous token rows. RK4 costs 4*n_loops evaluations and is therefore
// only feasible when the budget covers at least four evaluations per pass.
// A RED analysis or non-contractive operator is refused with mode OFF and
// safe=false.
//
// Every report carries a canonical JSON receipt (fixed key order, deterministic
// number formatting, null for non-finite values) and its FIPS 180-4 SHA-256.
// verify_receipt() recomputes both and detects tamper.
//
// Seams for wiring (not a production call path): looped_transformer
// LoopConfig pass_alpha/mode semantics, llama-context loop env/config, adaptive
// depth per-token hints, runtime_profiles loop.* validation and
// implicit_loop_solver mode controls.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace loop_stability {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr int32_t kHardMaxDim = 4096;
inline constexpr int32_t kHardMaxSteps = 512;
inline constexpr int32_t kHardMaxRows = 256;
inline constexpr int32_t kHardMaxEvalBudget = 4096;
inline constexpr int32_t kHardMaxProbeDirections = 32;
inline constexpr int32_t kMaxJacobianDim = 16;
inline constexpr int32_t kMaxLoopsCap = 8;

inline constexpr double kNotAvailable = std::numeric_limits<double>::quiet_NaN();

// "classical-cpu-deterministic" (contains no quantum claim).
const char * execution_class() noexcept;
// Honest scope statement: classical CPU calibration, no quantum/speedup.
const char * claim() noexcept;
// Prototype scope: synthetic fixtures, no live-model accuracy claim.
const char * scope_note() noexcept;

enum class Status : int32_t {
    Ok = 0,
    NoDataTooFewIterations = -1,
    NoDataNonFinite = -2,
    NoDataDegenerate = -3,
    NoDataInvalidConfig = -4,
    NoDataEmpty = -5,
    NoDataOperatorError = -6,
    NoDataBudgetExhausted = -7,
    RedDivergence = -8,
};

// Typed stable reason string ("OK:...", "NODATA:...", "RED:...").
const char * status_reason(Status status) noexcept;
bool status_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// Deterministic fixed-point operator. Returns 0 on success. A non-zero return
// is a typed operator failure; a non-finite output is NODATA:non-finite.
using EvalFn = int32_t (*)(const double * h, double * out, int32_t dim, void * ctx);

// Optional row grouping: row_of_element[i] in [0, n_rows), contiguous ranges,
// every row non-empty and rows ordered 0..n_rows-1. Null map selects one row.
struct TraceView {
    int32_t dim = 0;
    int32_t n_samples = 0;       // samples of (h_k, F(h_k))
    const double * h = nullptr;  // n_samples * dim, row-major h_k
    const double * f = nullptr;  // n_samples * dim, row-major F(h_k)
    const int32_t * row_of_element = nullptr;
    int32_t n_rows = 0;          // 0 with null map -> one row
};

struct Problem {
    int32_t dim = 0;
    EvalFn eval = nullptr;
    void * ctx = nullptr;
    const int32_t * row_of_element = nullptr;
    int32_t n_rows = 0;
};

struct CalibrationInput {
    TraceView trace;        // optional recorded trace
    Problem problem;        // optional deterministic operator
    const double * h0 = nullptr; // required when trace is empty and problem set
    int32_t h0_len = 0;
};

struct AnalyzerConfig {
    int32_t min_steps = 4;             // samples required for analysis
    int32_t max_steps = 256;           // hard cap on samples consumed
    int32_t min_rate_steps = 3;        // samples required to estimate decay
    int32_t eval_budget = 64;          // operator evaluations (trace + probes)
    int32_t max_probe_directions = 4;  // directional probes when dense J skipped
    double probe_epsilon = 1e-4;       // finite-difference step scale
    double divergence_limit = 1e6;     // residual growth multiple cap
    double divergence_growth = 1.05;   // per-step growth threshold
    double oscillatory_cosine = 0.25;  // residual alignment floor
    double target_tol = 1e-6;          // early-exit residual target
    double degenerate_tol = 1e-14;     // zero/nonprogress threshold
    bool enable_operator_probes = true;
    bool build_dense_jacobian = true;
    // Caller-provided provenance label copied into the receipt. Prototype
    // fixtures use "SYNTHETIC"; the analyzer never infers provenance.
    std::string evidence_label = "SYNTHETIC";
};

AnalyzerConfig default_analyzer_config();
bool analyzer_config_valid(const AnalyzerConfig & cfg) noexcept;
// "OK" or a typed "NODATA:..." field reason.
const char * analyzer_config_reason(const AnalyzerConfig & cfg) noexcept;

struct RowAnalysis {
    int32_t row = 0;
    int32_t first_element = 0;
    int32_t elements = 0;
    double initial_residual = kNotAvailable;
    double final_residual = kNotAvailable;
    double best_residual = kNotAvailable;
    double residual_decay_rate = kNotAvailable;
    double contraction_estimate = kNotAvailable;
    double lipschitz_proxy = kNotAvailable;
    double oscillation_score = kNotAvailable;
    int32_t steps_to_target = -1;
    bool converged = false;
    bool oscillatory = false;
    bool diverging = false;
    Status status = Status::NoDataInvalidConfig;
};

struct StabilityAnalysis {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    std::string method = "none"; // trace | trace+probe | operator-picard | operator-picard+probe
    std::string evidence_label = "SYNTHETIC";
    int32_t dim = 0;
    int32_t n_rows = 0;
    int32_t samples_input = 0;
    int32_t samples_used = 0;
    int64_t evaluations_used = 0;
    int32_t probe_evaluations = 0;
    double initial_residual = kNotAvailable;
    double final_residual = kNotAvailable;
    double best_residual = kNotAvailable;
    double residual_decay_rate = kNotAvailable;
    double contraction_estimate = kNotAvailable;
    double spectral_radius_estimate = kNotAvailable;
    double lipschitz_proxy = kNotAvailable;
    double conditioning_proxy = kNotAvailable;
    std::string spectral_basis = "none";
    std::string conditioning_basis = "none";
    double oscillation_score = kNotAvailable;
    bool oscillatory = false;
    bool diverging = false;
    bool nonfinite = false;
    bool degenerate = false;
    bool picard_consistent = false;
    int32_t steps_to_target = -1;
    std::vector<RowAnalysis> rows;
};

enum class RecommendedMode : int32_t {
    Off = 0,
    AnchoredBanachCore = 1,
    HeunRk2Midpoint = 2,
    AcceleratedFixedPoint = 3,
    Anderson = 4, // implicit-loop future mode; requires graph change
    Rk4Residual = 5, // shipped mode 4; four core evaluations per pass
};

const char * mode_name(RecommendedMode mode) noexcept;

enum class Schedule : int32_t {
    Constant = 0,       // decay_gamma == 1, alpha_p == alpha_0
    GeometricDecay = 1, // alpha_p = clamp(alpha_0 * gamma^(p-1), 0.01, 1)
};

const char * schedule_name(Schedule schedule) noexcept;

struct LoopParameters {
    int32_t n_loops = 1;
    double alpha0 = 0.35;
    double gamma = 0.65;
    Schedule schedule = Schedule::GeometricDecay;
    // implicit_loop_solver / future graph seam parameters
    double momentum = 0.0;
    double damping = 1.0;
    int32_t anderson_memory = 4;
    double anderson_regularization = 1e-12;
    double trust_region = 64.0;
    // early exit / per-token behavior
    bool per_row_early_exit = false;
    double early_exit_residual_tol = 1e-6;
    int32_t core_evaluations_per_step = 1;
};

struct RecommendConfig {
    int32_t eval_budget = 16; // total loop core evaluations allowed
    int32_t min_loops = 1;
    int32_t max_loops = 8;
    double target_tol = 1e-6;
    bool allow_graph_change = false; // include Anderson (future implicit mode)
    bool allow_heun = true;
    bool allow_nesterov = true;
    bool allow_anderson = true;
    bool allow_off = true;
    bool allow_rk4 = true; // include shipped mode 4 (4 evaluations per pass)
};

RecommendConfig default_recommend_config();
bool recommend_config_valid(const RecommendConfig & cfg) noexcept;
const char * recommend_config_reason(const RecommendConfig & cfg) noexcept;

struct RowLoopHint {
    int32_t row = 0;
    int32_t loops_to_target = -1;
    bool reaches_target = false;
};

struct Recommendation {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    RecommendedMode mode = RecommendedMode::Off;
    std::string mode_name = "off";
    int32_t looped_transformer_mode = 0; // 0..4 shipped (4=RK4_RESIDUAL); -1 for Anderson seam
    bool requires_graph_change = false;
    bool safe = false;
    bool reaches_target = false;
    int32_t eval_budget = 0;
    int64_t estimated_evaluation_cost = 0;
    int32_t estimated_evals_to_target = -1;
    double predicted_final_residual = kNotAvailable;
    std::string prediction_basis = "none";
    LoopParameters params;
    std::vector<RowLoopHint> row_loops;
    std::string rationale;
};

struct Report {
    StabilityAnalysis analysis;
    Recommendation recommendation;
    std::string canonical_json;
    std::string receipt_sha256;
};

// Analyze supplied trace and/or operator under bounded memory/evaluation caps.
StabilityAnalysis analyze(const CalibrationInput & input, const AnalyzerConfig & cfg);
// Recommend a loop mode/parameters from an analysis under an eval budget.
Recommendation recommend(const StabilityAnalysis & analysis, const RecommendConfig & cfg);
// Seal analysis + recommendation into canonical JSON + SHA-256 receipt.
Report seal_report(const StabilityAnalysis & analysis, const Recommendation & recommendation);
// Convenience: analyze, recommend, seal.
Report analyze_and_recommend(const CalibrationInput & input,
                             const AnalyzerConfig & acfg,
                             const RecommendConfig & rcfg);

std::string canonical_json(const Report & report);
std::string receipt_sha256(const Report & report);
// Recomputes canonical JSON and SHA-256 and compares; catches tamper/encoding.
bool verify_receipt(const Report & report) noexcept;
// Standalone FIPS 180-4 SHA-256 over bytes/text (hex lowercase).
std::string sha256_hex(const std::string & text);

} // namespace loop_stability
} // namespace cyber_llama
