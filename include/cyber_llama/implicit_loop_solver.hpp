#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic implicit-depth / equilibrium loop solver prototype.
//
// Purely CLASSICAL CPU arithmetic. There is no quantum algorithm, no quantum
// speedup claim, no random sampling, no wall clock and no llama/ggml dependency.
// This is model-agnostic control logic for a fixed-point operator
//     h_{k+1} = F(h_k),      h* = F(h*)
// expressed as the residual ODE
//     dh/ds = F(h) - h = g(h)
// and solved with several deterministic methods:
//
//   * Anderson   - safeguarded type-II Anderson acceleration, bounded memory
//                  m in [2, 8], damping beta, trust-region step guard, a
//                  Tikhonov-regularised least-squares solve with a pivot /
//                  conditioning guard, and a Banach fallback when the system is
//                  singular, ill-conditioned or the step is out of trust region.
//   * Nesterov   - heavy-ball / Nesterov momentum with a bounded schedule and an
//                  adaptive momentum restart when the residual regresses.
//   * Rk4Dopri   - adaptive explicit Dormand-Prince (DOPRI5) integration of the
//                  residual ODE with the embedded 4th-order error estimate, step
//                  accept/reject, FSAL reuse and per-token early exit.
//   * Banach     - matched control: damped Picard iteration with early exit.
//   * HeunRk2    - matched control: explicit midpoint RK2, 2 evaluations/step.
//   * FixedCount - matched control: damped Picard for exactly max_iters steps,
//                  no residual-based early exit (a fixed compute budget).
//
// Every solve produces a deterministic receipt: a canonical string hashed with
// SHA-256 over the status, stats, per-token certificates and the returned
// iterate bytes. verify_certificate() recomputes it and detects tamper.
//
// Per-token adaptive depth: when a Problem supplies a contiguous token map, a
// token whose residual RMS drops below tol * token_tol_scale is frozen for the
// remaining iterations and its depth is recorded in the certificate. Tokens are
// grouped by contiguous element ranges.
//
// Statuses are typed. Absence of evidence is never a pass:
//   Converged            -> "OK:converged"
//   MaxIters             -> "NODATA:max-iters-unconverged"
//   Stalled              -> "RED:stalled-rollback"
//   Diverged             -> "RED:diverged"
//   NoDataInvalidConfig  -> "NODATA:invalid-config"
//   NoDataNonFinite      -> "NODATA:non-finite"
//   NoDataEmpty          -> "NODATA:empty"
//   NoDataOperatorError  -> "NODATA:operator-error"
// On a non-converged exit the solver returns the best iterate seen (lowest
// residual) with rolled_back=true when the last iterate was worse.
//
// Synthetic operators in the unit test are fixtures only. A green unit test is
// not a live-model accuracy claim and this module has no production call path.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace implicit_loop {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr int32_t kHardMaxIters = 1024;
inline constexpr int32_t kMinAndersonMemory = 2;
inline constexpr int32_t kMaxAndersonMemory = 8;

// "classical-cpu-deterministic"
const char * execution_class() noexcept;
// Explicit scope statement: classical CPU solver, no quantum speedup claim.
const char * claim() noexcept;

enum class Mode : int32_t {
    Anderson = 0,
    Nesterov = 1,
    Rk4Dopri = 2,
    Banach = 3,
    HeunRk2 = 4,
    FixedCount = 5,
};

const char * mode_name(Mode mode) noexcept;

enum class Status : int32_t {
    Converged = 0,
    MaxIters = 1,
    Stalled = 2,
    Diverged = 3,
    NoDataInvalidConfig = -1,
    NoDataNonFinite = -2,
    NoDataEmpty = -3,
    NoDataOperatorError = -4,
};

// Typed reason string ("OK:...", "NODATA:...", "RED:...").
const char * status_reason(Status status) noexcept;
// True only for Converged. MaxIters/Stalled/Diverged are not success.
bool status_ok(Status status) noexcept;

struct Config {
    Mode    mode = Mode::Anderson;
    int32_t max_iters = 32;      // [1, kHardMaxIters]
    int32_t min_iters = 0;       // [0, max_iters]
    double  tol = 1e-8;          // residual RMS target, > 0
    double  damping = 1.0;       // beta in (0, 1]
    int32_t anderson_memory = 4; // clamped by sanitize_config to [2, 8]
    double  anderson_regularization = 1e-12; // >= 0, relative Tikhonov weight
    double  trust_region = 64.0; // max ||step|| / (1 + ||h||), > 0
    double  momentum = 0.5;      // heavy-ball cap, [0, 1)
    double  step_scale = 1.0;    // initial ODE step s0, in [min_step, max_step]
    double  min_step = 1e-6;
    double  max_step = 8.0;
    double  rtol = 1e-6;         // ODE embedded error tolerances; not both zero
    double  atol = 1e-9;
    bool    per_token_halt = true;
    double  token_tol_scale = 1.0; // per-token tolerance multiplier, > 0
    int32_t stall_window = 4;      // >= 2 consecutive non-improving iterates
    double  divergence_limit = 1e6; // residual multiples of max(initial, 1)
};

Config default_config(Mode mode = Mode::Anderson);
// Explicit, documented clamping into the valid ranges (memory -> [2, 8], ...).
// solve_* never clamps silently: it fails closed with NoDataInvalidConfig.
Config sanitize_config(const Config & cfg);
bool config_valid(const Config & cfg) noexcept;
// "OK" or a typed "NODATA:..." field reason.
const char * config_reason(const Config & cfg) noexcept;

// Deterministic fixed-point operator. Returns 0 on success. A non-zero return
// is a typed operator failure; a non-finite output is NODATA:non-finite.
using EvalFn = int32_t (*)(const double * h, double * out, int32_t dim, void * ctx);

struct Problem {
    int32_t dim = 0;
    EvalFn  eval = nullptr;
    void  * ctx = nullptr;
    // Optional contiguous token map: token_of_element[i] in [0, n_tokens),
    // each token a contiguous element range. Null selects one token.
    const int32_t * token_of_element = nullptr;
    int32_t n_tokens = 0;
};

struct TokenCertificate {
    int32_t token = 0;
    int32_t first_element = 0;
    int32_t elements = 0;
    int32_t iterations = 0;      // adaptive depth for this token
    double  final_residual = 0.0; // residual RMS of the returned iterate
    bool    converged = false;
    Status  status = Status::NoDataInvalidConfig;
};

struct Stats {
    int64_t evaluations = 0;   // total F calls, including failed ones
    int32_t iterations = 0;    // update attempts (ODE: attempted steps)
    int32_t accepted_steps = 0;
    int32_t rejected_steps = 0;
    int32_t fallback_count = 0;
    int32_t token_early_exits = 0;
    double  initial_residual = 0.0;
    double  final_residual = 0.0; // of the returned iterate (best on rollback)
    double  best_residual = 0.0;
    double  convergence_rate = 0.0; // estimated geometric factor per iteration
    bool    certificate_valid = false;
};

struct Result {
    Status status = Status::NoDataInvalidConfig;
    Mode   mode = Mode::Anderson;
    Config config;
    std::vector<double> h;
    std::vector<TokenCertificate> tokens;
    Stats stats;
    bool rolled_back = false;
    std::string certificate_sha256;
};

std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);
std::string certificate_sha256(const Result & result);
bool verify_certificate(const Result & result) noexcept;

Result solve_vector(const Problem & problem, const double * h0, const Config & cfg);
Result solve_scalar(double (*f)(double, void *), void * ctx, double h0, const Config & cfg);

// Suggested wiring onto the existing looped-transformer modes (numeric values
// match cyber_llama::loop::LoopMode). This is a suggestion, not a call path.
enum class SuggestedLoopMode : int32_t {
    Off = 0,
    AnchoredBanachCore = 1,
    HeunRk2Midpoint = 2,
    FutureImplicit = 3, // needs graph/ABI changes; not shipped
};

struct WiringSuggestion {
    SuggestedLoopMode loop_mode = SuggestedLoopMode::Off;
    int32_t core_evaluations_per_step = 0;
    int32_t passes = 1;
    bool requires_graph_change = false;
    const char * note = "";
};

WiringSuggestion suggest_wiring(Mode mode, int32_t n_loops);

} // namespace implicit_loop
} // namespace cyber_llama
