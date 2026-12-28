#pragma once

// -----------------------------------------------------------------------------
// Phase-2 deterministic implicit-depth / equilibrium loop solver R&D module.
//
// Classical CPU arithmetic only. No quantum algorithm or quantum speedup claim.
// No wall clock, no randomness except the explicit deterministic RandomControl
// baseline driven by a user-supplied seed. No llama/ggml dependency.
//
// This module extends the R308 `implicit_loop_solver` prototype with:
//   * strictly budgeted baseline controls (Banach, FixedCount, Heun RK2,
//     Anderson, Nesterov, DOPRI5),
//   * negative controls (ZeroControl, deterministic RandomControl),
//   * stronger variants: hybrid adaptive controller, restarted Anderson,
//     adaptive-relaxation Nesterov, scheduled-tolerance/regularization
//     Anderson, mixed DOPRI/Anderson, cheap 3(2) DOPRI subset (Bogacki-Shampine
//     RK23 with FSAL), and scheduled ODE tolerance.
//
// Budget contract (hard, never overshot):
//   * `eval_budget` counts every F evaluation, including the initial probe.
//     `evaluations <= eval_budget` always holds, including on failures.
//   * `work_budget` (0 => eval_budget * dim * 64) caps deterministic work
//     units: one F evaluation costs `dim`; a vector operation costs `dim`;
//     Anderson normal-equation work costs a documented function of dim/memory.
//     These are deterministic operation-count proxies, not cycle-accurate
//     hardware counts.
//
// Safety contract:
//   * Non-finite / operator-error / budget exhaustion are typed statuses.
//   * Any candidate whose residual exceeds the divergence limit or whose norm
//     exceeds the hard cap is rolled back; the returned iterate is always the
//     best finite iterate seen.
//   * Status Converged is emitted only when the returned iterate residual is
//     <= tol; every other outcome is NODATA/RED.
//   * Each solve produces a canonical SHA-256 receipt; verify_certificate()
//     recomputes it and detects tamper.
//
// Synthetic operators in tests/benchmarks are fixtures only. This module has
// no production llama-graph call path; see the R&D receipt for registration
// needs.
// -----------------------------------------------------------------------------

#include "cyber_llama/implicit_loop_solver.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace implicit_loop_p2 {

using implicit_loop::Problem;
using implicit_loop::Status;

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr int32_t kHardMaxIters = 65536;
inline constexpr int64_t kHardMaxEvalBudget = 1000000;
inline constexpr int32_t kMinAndersonMemory = 2;
inline constexpr int32_t kMaxAndersonMemory = 8;

const char * execution_class() noexcept;
const char * claim() noexcept;

enum class Mode : int32_t {
    Banach = 0,
    FixedCount = 1,
    HeunRk2 = 2,
    Anderson = 3,
    Nesterov = 4,
    Rk4Dopri = 5,
    ZeroControl = 6,
    RandomControl = 7,
    HybridAdaptive = 8,
    RestartedAnderson = 9,
    AdaptiveNesterov = 10,
    ScheduledAnderson = 11,
    DopriAnderson = 12,
    Rk23 = 13,
    DopriTolSchedule = 14,
};

const char * mode_name(Mode mode) noexcept;

struct Config {
    Mode    mode = Mode::HybridAdaptive;
    int32_t max_iters = 64;          // [1, kHardMaxIters]
    int64_t eval_budget = 64;        // [1, kHardMaxEvalBudget], includes initial probe
    int64_t work_budget = 0;         // 0 => eval_budget * dim * 64
    double  tol = 1e-8;              // residual RMS target, > 0
    double  damping = 1.0;           // beta in (0, 1]
    int32_t anderson_memory = 4;     // [2, 8]
    double  anderson_regularization = 1e-12;
    double  trust_region = 64.0;     // > 0
    double  momentum = 0.5;          // [0, 1)
    double  step_scale = 1.0;        // initial ODE step, in [min_step, max_step]
    double  min_step = 1e-6;
    double  max_step = 8.0;
    double  rtol = 1e-9;             // ODE embedded error tolerance; not both zero
    double  atol = 1e-12;
    int32_t stall_window = 4;        // >= 2
    double  divergence_limit = 1e6;  // residual multiples of max(initial, 1)

    // Phase-2 variant controls (defaults are the pre-registered controller).
    int32_t restart_period = 4;      // >= 1; restarted Anderson / schedules
    double  relax_min = 0.05;        // adaptive relaxation floor
    double  relax_max = 1.0;         // adaptive relaxation ceiling
    double  backtrack_factor = 0.5;  // on rejection
    double  grow_factor = 1.25;      // on success
    double  rotate_threshold = -0.2; // residual cosine below => oscillation
    double  stiff_ratio = 0.8;       // residual/step ratio => stiff proxy
    int32_t ode_max_attempts = 4;    // cap on ODE attempts inside hybrid/mixed
    int32_t hybrid_ode_kind = 0;     // 0 = RK23 cheap subset, 1 = DOPRI5
    double  tol_schedule_initial_scale = 64.0; // >= 1
    uint64_t seed = 1;               // RandomControl deterministic seed
    double  random_step_scale = 0.5; // > 0
};

Config default_config(Mode mode = Mode::HybridAdaptive);
Config sanitize_config(const Config & cfg);
bool config_valid(const Config & cfg) noexcept;
const char * config_reason(const Config & cfg) noexcept;

struct Stats {
    int64_t evaluations = 0;       // exact F calls (<= eval_budget)
    int64_t work_units = 0;        // deterministic operation-count proxy (<= work_budget)
    int32_t iterations = 0;
    int32_t accepted_steps = 0;
    int32_t rejected_steps = 0;
    int32_t rollbacks = 0;         // candidates discarded and prior state restored
    int32_t fallbacks = 0;         // solver-internal fallbacks to safer action
    int32_t restarts = 0;          // history/momentum restarts
    int32_t controller_switches = 0;
    int32_t ode_attempts = 0;
    int32_t ode_rejects = 0;
    int32_t banach_steps = 0;
    int32_t anderson_steps = 0;
    int32_t nesterov_steps = 0;
    int32_t ode_steps = 0;
    int32_t random_steps = 0;
    double  initial_residual = 0.0;
    double  final_residual = 0.0;
    double  best_residual = 0.0;
    double  convergence_rate = 0.0;
    bool    budget_exhausted = false;
    bool    certificate_valid = false;
};

struct Result {
    Status status = Status::NoDataInvalidConfig;
    Mode   mode = Mode::HybridAdaptive;
    Config config;
    std::vector<double> h;
    Stats  stats;
    bool   rolled_back = false;
    std::string certificate_sha256;
};

std::string certificate_sha256(const Result & result);
bool verify_certificate(const Result & result) noexcept;

Result solve_vector(const Problem & problem, const double * h0, const Config & cfg);
Result solve_scalar(double (*f)(double, void *), void * ctx, double h0, const Config & cfg);

} // namespace implicit_loop_p2
} // namespace cyber_llama
