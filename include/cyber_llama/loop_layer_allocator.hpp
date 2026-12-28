// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_layer_allocator; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic PER-LAYER / PER-BLOCK adaptive loop allocation
// prototype (R362).
//
// Purely CLASSICAL CPU arithmetic. There is no quantum algorithm, no quantum
// speedup claim, no random sampling, no wall clock, no llama/ggml dependency
// and no fabricated model-quality claim. Every metric below is an ESTIMATE or
// a MEASUREMENT on supplied synthetic fixtures; a green test is not a
// live-model accuracy claim and this prototype has no production call path.
//
// Problem: a layered residual model/core has L layers (blocks). Each layer l
// has a transition/fixed-point map F_l and a per-layer cost (evaluations per
// loop pass depends on the layer's solver mode). A single GLOBAL evaluation
// budget must be split across layers. Instead of one uniform core loop count
// for every layer, this allocator estimates each layer's contraction,
// residual sensitivity, conditioning and oscillation need from bounded
// traces/operator probes, then assigns an integer loop depth in [1, 8] per
// layer so that the predicted aggregate residual is minimised per consumed
// core evaluation.
//
// Estimation (all proxies, never declared exact):
//   * contraction / spectral-radius proxy: median of consecutive residual
//     norm ratios ||F(h_{k+1})-h_{k+1}|| / ||F(h_k)-h_k||;
//   * conditioning proxy: dispersion of per-element residual decay rates
//     (max/min rate, clipped to [1, 1e6]);
//   * oscillation score: mean cosine alignment of consecutive residual
//     vectors mapped to [0, 1] (1 = fully anti-aligned);
//   * residual sensitivity: marginal residual reduction r0 * -ln(q) * q;
//   * need: sensitivity amplified by oscillation and log-conditioning.
//
// Modes (per layer, one pass each unless noted):
//   Banach      1 eval/pass   h <- F(h)
//   Anchored    1 eval/pass   h <- (1-a) F(h) + a h0, a = 0.25
//   Heun        2 evals/pass  explicit midpoint RK2 on the residual ODE
//   Accelerated 1 eval/pass   Nesterov-style momentum with residual restart
//   Rk4Lite     4 evals/pass  classical RK4 on the residual ODE
// mode_effective_contraction() is an explicitly labelled MODEL used only for
// prediction; execute_plan() runs the real deterministic iteration and the
// observed residual can disagree with the prediction (the receipt records
// both).
//
// Allocation strategies (same budget, deterministic):
//   * allocate_plan          - adaptive marginal residual gain per evaluation,
//                              hysteresis-weighted against previous_depths;
//   * make_uniform_plan      - matched control: one depth for every layer;
//   * make_static_plan       - matched control: caller-supplied fixed depths;
//   * make_residual_greedy_plan - matched control: naive "spend where the
//                              current residual is largest" heuristic.
//
// Phase-2 proxy variants (all still MODEL proxies, never measurements):
//   LayerEstimate now also carries per-element forward-error curves derived
//   from the probe-estimated element rates/residuals:
//     forward_error_fixed[d]  - distance to the estimated fixed point at depth d
//     forward_error_ref[d]    - distance to the reference_depth iterate at depth d
//     forward_residual[d]     - residual RMS at depth d
//   The legacy objective (coarse <=4 decay modes) is preserved unchanged as
//   ProxyObjective::LegacyAggregate. New objectives select per-element forward
//   error (fixed-point or finite-reference), optional residual tie-break,
//   per-layer convergence gates, within-layer holdout probe calibration, and a
//   two-round reallocation executor with warm-start state reuse and hysteresis.
//
// Guards / hysteresis / fallback:
//   * min_depth/max_depth clamp, hard caps on layers/dim/budget/samples;
//   * non-contractive (q >= 1) or diverging layers are RED: kept at min depth
//     unless allow_red_layers, flagged, never silently treated as converged;
//   * previous_depths biases the greedy score (+/- hysteresis_margin) so a
//     small predicted gain does not churn the allocation between rounds;
//   * budget too small for min depth everywhere: fallback serves layers in
//     order while affordable and the plan is NODATA:budget-exhausted; with
//     enable_fallback = false nothing is served.
//
// Typed absence/refusal (never a zero, guess or pass):
//   NoDataBudgetExhausted -> "NODATA:budget-exhausted"
//   NoDataInvalidConfig   -> "NODATA:invalid-config"
//   NoDataNonFinite       -> "NODATA:non-finite"
//   NoDataMissingLayer    -> "NODATA:missing-layer"
//   NoDataDegenerate      -> "NODATA:degenerate-trace"
//   NoDataUnconverged     -> "NODATA:unconverged"
//   NoDataOperatorError   -> "NODATA:operator-error"
//   RedDivergence         -> "RED:divergence-detected"
//   RedStalled            -> "RED:non-contractive"
//
// Every report carries a canonical JSON receipt (fixed key order, deterministic
// number formatting, null for non-finite values) and its FIPS 180-4 SHA-256.
// verify_receipt() recomputes both and detects tamper.
//
// Seams for wiring (not a production call path): looped_transformer per-layer
// loop counts / LoopConfig modes, llama-graph block scheduling, adaptive depth
// per block, runtime_profiles loop.* validation, and implicit_loop_solver
// per-layer mode controls.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace loop_alloc {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr int32_t kMinDepth = 1;
inline constexpr int32_t kMaxDepth = 8;
inline constexpr int32_t kHardMaxLayers = 64;
inline constexpr int32_t kHardMaxDim = 4096;
inline constexpr int32_t kHardMaxBudget = 65536;
inline constexpr int32_t kHardMaxSamples = 512;

inline constexpr double kNotAvailable = std::numeric_limits<double>::quiet_NaN();
inline constexpr int32_t kMaxDecayModes = 4;

// One bounded summary decay mode: a group of elements sharing an estimated
// residual decay rate, with the group's initial residual norm. Used only for
// the allocation prediction, never reported as a measurement.
struct DecayMode {
    double rate = kNotAvailable;
    double residual = kNotAvailable;
};

// "classical-cpu-deterministic" (contains no quantum claim).
const char * execution_class() noexcept;
// Honest scope statement: classical CPU control logic, no quantum/speedup.
const char * claim() noexcept;
// Prototype scope: synthetic fixtures, no live-model accuracy claim.
const char * scope_note() noexcept;

enum class Status : int32_t {
    Ok = 0,
    NoDataBudgetExhausted = -1,
    NoDataInvalidConfig = -2,
    NoDataNonFinite = -3,
    NoDataMissingLayer = -4,
    NoDataDegenerate = -5,
    NoDataUnconverged = -6,
    NoDataOperatorError = -7,
    RedDivergence = -8,
    RedStalled = -9,
};

// Typed stable reason string ("OK:...", "NODATA:...", "RED:...").
const char * status_reason(Status status) noexcept;
bool status_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

enum class LayerMode : int32_t {
    Banach = 0,
    Anchored = 1,
    Heun = 2,
    Accelerated = 3,
    Rk4Lite = 4,
};

// Phase-2 allocation proxy objective (MODEL only; default preserves legacy).
enum class ProxyObjective : int32_t {
    LegacyAggregate = 0,            // existing <=4-mode aggregate predicted_error
    ForwardFixedPoint = 1,          // per-element forward error to fixed point
    ForwardReference = 2,           // per-element forward error vs reference_depth
    ForwardReferenceResidualTie = 3, // forward-reference + residual tie weight
};

// Phase-2b forward MODEL estimation mode (default preserves ElementAbs).
// Phase-2 P2-A3 adds trajectory/oscillation-aware models (all still MODEL
// predictors, never live-model measurements):
//   * DampedRotational / MultiModeAR / AdaptiveAR fit a shared vector AR(p)
//     recurrence r_k = sum_j c_j r_{k-j} to the bounded multi-pass residual
//     trajectory and propagate it to the finite reference depth; error curves
//     are the exact suffix-sum distances of the predicted iterate trajectory
//     (DampedRotational=p2, MultiModeAR=p4, AdaptiveAR picks p in 1..4 by BIC).
//   * ElementAR2 fits an independent scalar AR(2) per element.
//   * HybridDynamics extends HybridFit selection with the AR trajectory models.
enum class ForwardModel : int32_t {
    ElementAbs = 0,       // per-element absolute residual ratios (Phase-2a)
    ElementSigned = 1,    // per-element signed rates (handles oscillatory q<0)
    VectorSpectral = 2,   // vector residual norm ratio + mean cosine (rotations)
    KrylovOperator = 3,   // local linear operator from residual trajectory
    HybridFit = 4,        // per-layer pick signed/vector/krylov by probe fit
    DampedRotational = 5, // vector AR(2) damped-rotational trajectory fit
    MultiModeAR = 6,      // vector AR(4) multi-mode trajectory fit
    AdaptiveAR = 7,       // vector AR(p), p=1..4 selected by BIC on trajectory
    ElementAR2 = 8,       // per-element scalar AR(2) trajectory fit
    HybridDynamics = 9,   // signed/vector/krylov + AR(2)/AR(4) by probe fit
    AdaptiveARAIC = 10,   // vector AR(p), p=1..4 selected by AIC (P2-A4 variant)
    AdaptiveARRidge = 11, // vector AR(p), p=1..4 BIC with stronger ridge (P2-A4)
};

const char * mode_name(LayerMode mode) noexcept;
// Core evaluations consumed by one loop pass of the mode.
int32_t mode_evaluations_per_pass(LayerMode mode) noexcept;
// MODEL ONLY: predicted per-pass contraction factor for a layer whose measured
// contraction is q. Anchored keeps q (the anchor stabilises, it does not change
// the asymptotic factor). Heun/Rk4Lite use their residual-ODE stability
// polynomials; Accelerated uses a sqrt-contraction momentum model. Never a
// measurement and never a guarantee.
double mode_effective_contraction(LayerMode mode, double q) noexcept;
const char * mode_prediction_basis(LayerMode mode) noexcept;

// Deterministic fixed-point operator for one layer. Returns 0 on success. A
// non-zero return is a typed operator failure; a non-finite output is
// NODATA:non-finite.
using EvalFn = int32_t (*)(const double * h, double * out, int32_t dim, void * ctx);

// One layer's estimation input. A recorded trace (h_k, F(h_k) pairs) is used
// when it has at least two samples; otherwise the callable operator is probed
// from h0 for at most AllocatorConfig::probe_samples evaluations.
struct LayerProbe {
    int32_t layer = 0;
    int32_t dim = 0;
    EvalFn eval = nullptr;
    void * ctx = nullptr;
    const double * h0 = nullptr;
    int32_t h0_len = 0;
    const double * trace_h = nullptr; // trace_samples * dim, row-major
    const double * trace_f = nullptr; // trace_samples * dim, row-major
    int32_t trace_samples = 0;
    LayerMode mode = LayerMode::Banach;
};

struct AllocatorConfig {
    int32_t total_budget = 32;      // total core evaluations across all layers
    int32_t min_depth = kMinDepth;  // [1, max_depth]
    int32_t max_depth = kMaxDepth;  // [min_depth, 8]
    int32_t probe_samples = 8;      // operator probes per layer for estimation
    int32_t reference_depth = 32;   // reference run for task error (NOT budgeted)
    double target_tol = 1e-6;       // residual target used for converged flags
    double divergence_limit = 1e6;  // residual growth multiple cap
    double contraction_floor = 1e-6; // zero/ratio guard
    double oscillatory_cosine = 0.25; // residual alignment floor
    double hysteresis_margin = 0.05;  // relative greedy-score bias, [0, 1)
    bool allow_red_layers = false;  // permit allocating above min to RED layers
    bool enable_fallback = true;    // serve affordable layers on budget shortage
    bool measure_reference = true;  // compute the separate reference run
    // Optional previous allocation (per layer index, -1 = none) for hysteresis.
    std::vector<int32_t> previous_depths;
    // Caller-provided provenance label copied into the receipt. Prototype
    // fixtures use "SYNTHETIC"; the allocator never infers provenance.
    std::string evidence_label = "SYNTHETIC";
    // Phase-2 proxy/variant controls. Default values preserve legacy behavior.
    ProxyObjective proxy_objective = ProxyObjective::LegacyAggregate;
    double residual_tie_weight = 0.0;   // in [0, 1e3]; used by ResidualTie
    bool convergence_gate = false;      // stop allocating once model meets tol
    double convergence_tol_scale = 1.0; // multiplier on target_tol for gate
    bool use_calibrated_forward = false; // within-layer holdout calibration
    double two_round_fraction = 0.5;    // round-1 budget share in (0, 1)
    ForwardModel forward_model = ForwardModel::ElementAbs;
};

AllocatorConfig default_config();
bool config_valid(const AllocatorConfig & cfg) noexcept;
// "OK" or a typed "NODATA:..." field reason.
const char * config_reason(const AllocatorConfig & cfg) noexcept;

struct LayerEstimate {
    int32_t layer = 0;
    LayerMode mode = LayerMode::Banach;
    Status status = Status::NoDataMissingLayer;
    int32_t dim = 0;
    int32_t samples_used = 0;
    int64_t probe_evaluations = 0;
    double residual0 = kNotAvailable;
    double final_residual = kNotAvailable;
    double contraction = kNotAvailable;
    double spectral_radius = kNotAvailable;
    double conditioning = kNotAvailable;
    double oscillation = kNotAvailable;
    double sensitivity = kNotAvailable;
    double need = kNotAvailable;
    double effective_horizon = kNotAvailable;
    int32_t n_modes = 0;
    DecayMode modes[kMaxDecayModes];
    // Phase-2 per-element forward-error MODEL curves at depths 0..kMaxDepth.
    // Only valid when forward_available is true; never a measurement.
    double forward_error_fixed[kMaxDepth + 1] = {};
    double forward_error_ref[kMaxDepth + 1] = {};
    double forward_residual[kMaxDepth + 1] = {};
    double forward_calibration = 1.0;
    bool forward_available = false;
    bool nodata = true;
    bool red = false;
    bool oscillatory = false;
    bool diverging = false;
    std::string basis = "none";
};

struct LayerAllocation {
    int32_t layer = 0;
    LayerMode mode = LayerMode::Banach;
    int32_t depth = 0;
    int32_t evals = 0;
    double predicted_residual = kNotAvailable;
    double final_residual = kNotAvailable;
    double task_error = kNotAvailable;
    bool executed = false;
    Status status = Status::NoDataInvalidConfig;
};

struct Plan {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    std::string strategy = "none";
    int32_t total_budget = 0;
    int32_t used_budget = 0;
    int32_t n_layers = 0;
    int32_t red_layers = 0;
    int32_t nodata_layers = 0;
    // NODATA layers that still received a fallback depth.
    int32_t fallback_layers = 0;
    std::string evidence_label = "SYNTHETIC";
    std::vector<LayerEstimate> estimates;
    std::vector<LayerAllocation> layers;
};

struct LayerResult {
    int32_t layer = 0;
    LayerMode mode = LayerMode::Banach;
    int32_t depth = 0;
    int32_t evals = 0;
    double initial_residual = kNotAvailable;
    // Last measured fixed-point residual (the pre-update residual for
    // multi-stage modes). task_error uses the returned iterate instead.
    double final_residual = kNotAvailable;
    double best_residual = kNotAvailable;
    double reference_residual = kNotAvailable;
    double task_error = kNotAvailable;
    int32_t steps_to_target = -1;
    bool converged = false;
    bool diverging = false;
    bool executed = false;
    Status status = Status::NoDataMissingLayer;
};

struct ExecutionReport {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    int32_t total_budget = 0;
    int32_t used_budget = 0;
    int32_t n_layers = 0;
    int32_t layers_executed = 0;
    int32_t layers_converged = 0;
    int32_t layers_red = 0;
    int32_t layers_nodata = 0;
    double residual_rms = kNotAvailable;
    double residual_max = kNotAvailable;
    double task_error_rms = kNotAvailable;
    double task_error_max = kNotAvailable;
    bool reference_available = false;
    std::vector<LayerResult> layers;
};

struct Report {
    Plan plan;
    ExecutionReport execution;
    std::string canonical_json;
    std::string receipt_sha256;
};

// Estimate one layer from a bounded trace or operator probe.
LayerEstimate estimate_layer(const LayerProbe & probe, const AllocatorConfig & cfg);

// Adaptive allocation: deterministic greedy marginal residual gain per
// evaluation with hysteresis, min/max depth, RED guards and fallback.
Plan allocate_plan(const std::vector<LayerEstimate> & estimates,
                   const AllocatorConfig & cfg);
// Matched control: the same integer depth for every layer under the budget.
Plan make_uniform_plan(const std::vector<LayerEstimate> & estimates,
                       const AllocatorConfig & cfg);
// Matched control: caller-supplied fixed depths (clamped, deterministically
// reduced if they exceed the budget).
Plan make_static_plan(const std::vector<LayerEstimate> & estimates,
                      const AllocatorConfig & cfg,
                      const std::vector<int32_t> & depths);
// Matched control: naive heuristic that always upgrades the layer with the
// largest current predicted residual (ignores marginal gain and cost).
Plan make_residual_greedy_plan(const std::vector<LayerEstimate> & estimates,
                               const AllocatorConfig & cfg);

// ---------------------------------------------------------------------------
// Phase-2 P2-A3: deterministic runtime depth-plan consumption seam.
//
// Converts a heterogeneous per-layer Plan into a bounded, validated execution
// schedule that a layer runtime can consume without re-planning. Fails closed
// with typed NODATA on malformed plans (empty/layer-count mismatch, depth out
// of [min_depth,max_depth], duplicate layer ids, eval/budget mismatch,
// NODATA/RED planned layers). The local libllama loop runtime currently lacks
// a per-layer depth consumer, so live_runtime_supported is ALWAYS false and
// live_runtime_reason is always "NODATA:live-depth-plan-consumption"; this
// seam validates/consumes plans in the deterministic allocator execution path
// only and never fabricates a live-model claim.
// ---------------------------------------------------------------------------
struct RuntimeLayerSchedule {
    int32_t layer = 0;
    LayerMode mode = LayerMode::Banach;
    int32_t depth = 0;
    int32_t evals_per_pass = 1;
    int32_t evals = 0;
};

struct RuntimeDepthPlan {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    std::string strategy = "none";
    int32_t n_layers = 0;
    int32_t used_budget = 0;
    int32_t total_budget = 0;
    std::vector<RuntimeLayerSchedule> schedule;
    bool live_runtime_supported = false;
    std::string live_runtime_reason = "NODATA:live-depth-plan-consumption";
};

RuntimeDepthPlan build_runtime_depth_plan(const Plan & plan, const AllocatorConfig & cfg);

// Execute an allocation with the real deterministic per-layer iteration.
ExecutionReport execute_plan(const std::vector<LayerProbe> & probes,
                             const Plan & plan,
                             const AllocatorConfig & cfg);

// Seal a plan + execution into canonical JSON + SHA-256 receipt.
Report seal_report(const Plan & plan, const ExecutionReport & execution);
// Convenience: execute a plan and seal it.
Report run_plan(const std::vector<LayerProbe> & probes,
                const Plan & plan,
                const AllocatorConfig & cfg);
// Convenience: estimate, adaptively allocate, execute and seal.
Report run_adaptive(const std::vector<LayerProbe> & probes,
                    const AllocatorConfig & cfg);
// Phase-2: two-round convergence-aware reallocation with warm-start state
// reuse. Round 1 allocates two_round_fraction of the budget, executes and
// observes final residuals; round 2 updates the forward model from the
// observed state, stops layers whose measured residual <= target_tol, applies
// hysteresis against round-1 depths and allocates the remaining budget,
// continuing from the saved per-layer iterates (never re-running round 1).
Report run_adaptive_two_round(const std::vector<LayerProbe> & probes,
                              const AllocatorConfig & cfg);
// P2-A3 seam-aware overload: same two-round reallocation but with
// caller-supplied (e.g. measure_layer_map holdout-calibrated) estimates
// instead of re-estimating raw probes. Estimates must align with probes by
// order; size mismatch is a typed invalid-config fallback.
Report run_adaptive_two_round(const std::vector<LayerProbe> & probes,
                              const std::vector<LayerEstimate> & estimates,
                              const AllocatorConfig & cfg);

std::string canonical_json(const Report & report);
std::string receipt_sha256(const Report & report);
// Recomputes canonical JSON and SHA-256 and compares; catches tamper/encoding.
bool verify_receipt(const Report & report) noexcept;
// Standalone FIPS 180-4 SHA-256 over text (hex lowercase).
std::string sha256_hex(const std::string & text);

// ---------------------------------------------------------------------------
// Phase-2 P2-A2: production-reachable per-layer probe/measurement seam.
//
// A model adapter supplies a LayerMap: one calibration source and (optionally)
// one disjoint holdout source per layer, each either a bounded callable
// operator probe or a recorded (h_k, F(h_k)) trace. measure_layer_map() runs
// the bounded probes / reads the traces under hard per-layer and total probe
// budgets, estimates each layer with the configured forward Model, validates
// the model's forward residual prediction on the holdout source only, applies
// an optional clamped holdout calibration scale to the MODEL curves, and seals
// a deterministic canonical-JSON measurement receipt with SHA-256.
//
// Fail-closed: invalid config, oversized map/dim, probe budget overflow,
// operator error, non-finite values, missing/invalid holdout and holdout
// disagreement beyond the configured gate produce typed NODATA layers; an
// overall status is OK only when every layer measured and validated. The seam
// never fabricates a calibration from holdout and never treats calibration
// samples as holdout. No wall clock, no randomness, classical CPU arithmetic.
// ---------------------------------------------------------------------------

struct LayerMeasurementConfig {
    int32_t calibration_samples = 4;       // residuals fit window, [2, kHardMaxSamples]
    int32_t holdout_samples = 3;           // disjoint holdout residuals, [1, kHardMaxSamples]
    int32_t max_probe_evals_per_layer = 16; // calibration + holdout bound, [1, kHardMaxSamples*2]
    int64_t max_total_probe_evals = 4096;  // global bound across all layers
    int32_t max_layers = kHardMaxLayers;   // [1, kHardMaxLayers]
    bool require_holdout = true;
    bool apply_holdout_calibration = true;
    double calibration_scale_lo = 0.25;
    double calibration_scale_hi = 4.0;
    double holdout_rel_error_ceiling = 0.5; // fail-closed gate on |obs-pred|/max
    // P2-A3 opt-in (default false preserves P2-A2 single-depth holdout gate):
    // validate the predicted residual *shape* against every holdout residual
    // depth 1..holdout_samples-1 (RMS relative error) instead of only the final
    // holdout residual. Useful for oscillatory maps where one depth is phase
    // sensitive.
    bool holdout_multi_depth = false;
    // P2-A4 opt-in: exponent applied to the holdout residual ratio before
    // clamping (1.0 preserves legacy scaling; 0.5 is a damped geometric
    // shrinkage toward 1; 0.0 disables scaling). In [0,1].
    double holdout_calibration_exponent = 1.0;
    std::string evidence_label = "MEASURED";
};

struct LayerMap {
    // Calibration source per layer. LayerProbe.eval/ctx or trace_h/trace_f.
    std::vector<LayerProbe> layers;
    // Disjoint holdout source per layer; missing entries are typed NODATA.
    std::vector<LayerProbe> holdout;
    std::string model_id;
    std::string model_sha256;
    std::string source = "none";
    std::string provenance = "none";
};

struct LayerMeasurement {
    int32_t layer = -1;
    Status status = Status::NoDataMissingLayer;
    std::string reason = "NODATA:missing-layer";
    std::string basis = "none";
    std::string source_kind = "none";
    int32_t dim = 0;
    int32_t calibration_evals = 0;
    int32_t holdout_evals = 0;
    int32_t calibration_samples_used = 0;
    int32_t holdout_samples_used = 0;
    double calibration_residual0 = kNotAvailable;
    double calibration_final_residual = kNotAvailable;
    double holdout_residual0 = kNotAvailable;
    double holdout_final_residual = kNotAvailable;
    double predicted_holdout_residual = kNotAvailable;
    double holdout_ratio = kNotAvailable;
    double holdout_rel_error = kNotAvailable;
    double calibration_scale = 1.0;
    bool holdout_ok = false;
    bool converged = false;
};

struct MeasurementSet {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    int32_t n_layers = 0;
    int32_t calibration_evals = 0;
    int32_t holdout_evals = 0;
    int32_t nodata_layers = 0;
    int32_t red_layers = 0;
    std::string evidence_label = "MEASURED";
    std::string model_id;
    std::string model_sha256;
    std::string source = "none";
    std::string provenance = "none";
    std::vector<LayerMeasurement> layers;
    std::vector<LayerEstimate> estimates;
    std::string canonical_json;
    std::string receipt_sha256;
};

LayerMeasurementConfig default_measurement_config();
bool measurement_config_valid(const LayerMeasurementConfig & cfg) noexcept;
const char * measurement_config_reason(const LayerMeasurementConfig & cfg) noexcept;

// Measure a model/layer map with calibration/holdout separation and bounded
// probes; returns sealed estimates ready for allocate_plan()/execute_plan().
MeasurementSet measure_layer_map(const LayerMap & map,
                                 const LayerMeasurementConfig & mcfg,
                                 const AllocatorConfig & cfg);
std::string canonical_json(const MeasurementSet & set);
std::string measurement_receipt_sha256(const MeasurementSet & set);
bool verify_measurement_receipt(const MeasurementSet & set) noexcept;

} // namespace loop_alloc
} // namespace cyber_llama
