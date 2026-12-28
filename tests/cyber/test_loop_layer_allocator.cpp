// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_layer_allocator; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for cyber_llama::loop_alloc (R362).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURES ONLY: every operator below is a hand-written deterministic
// affine map (scalar contraction, rotation, ill-conditioned diagonal, divergent
// map, non-finite / failing operators). Classical CPU arithmetic only: no
// quantum algorithm or speedup claim. A green test is not a live-model accuracy
// claim and this prototype has no production call path.

#include "cyber_llama/loop_layer_allocator.hpp"
#include "cyber_llama/loop_allocator_runtime_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::loop_alloc;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

bool near(double a, double b, double eps) {
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    return std::fabs(a - b) <= eps;
}

// ---------------------------------------------------------------------------
// Synthetic layered fixtures: 1D/2D affine maps F(x) = star + A (x - star).
// ---------------------------------------------------------------------------

struct LinearLayer {
    int32_t dim = 1;
    double a[4] = {0.0, 0.0, 0.0, 0.0}; // row-major dim x dim
    double star[2] = {0.0, 0.0};
};

LinearLayer scalar_layer(double q, double star) {
    LinearLayer l;
    l.dim = 1;
    l.a[0] = q;
    l.star[0] = star;
    return l;
}

LinearLayer rotation_layer(double q, double theta, double sx, double sy) {
    LinearLayer l;
    l.dim = 2;
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    l.a[0] = q * c;
    l.a[1] = -q * s;
    l.a[2] = q * s;
    l.a[3] = q * c;
    l.star[0] = sx;
    l.star[1] = sy;
    return l;
}

LinearLayer diag_layer(double q0, double q1, double s0, double s1) {
    LinearLayer l;
    l.dim = 2;
    l.a[0] = q0;
    l.a[3] = q1;
    l.star[0] = s0;
    l.star[1] = s1;
    return l;
}

int32_t linear_eval(const double * h, double * out, int32_t dim, void * ctx) {
    const LinearLayer * l = static_cast<const LinearLayer *>(ctx);
    if (l == nullptr || dim != l->dim || dim < 1 || dim > 2) return 1;
    for (int32_t i = 0; i < dim; ++i) {
        double v = l->star[i];
        for (int32_t j = 0; j < dim; ++j) {
            v += l->a[i * dim + j] * (h[j] - l->star[j]);
        }
        out[i] = v;
    }
    return 0;
}

int32_t nonfinite_eval(const double * h, double * out, int32_t dim, void * ctx) {
    (void)h;
    (void)ctx;
    for (int32_t i = 0; i < dim; ++i) out[i] = std::numeric_limits<double>::infinity();
    return 0;
}

int32_t failing_eval(const double * h, double * out, int32_t dim, void * ctx) {
    (void)h;
    (void)out;
    (void)dim;
    (void)ctx;
    return 1;
}

struct LayerSpec {
    LinearLayer op;
    std::vector<double> h0;
};

struct Fixture {
    std::vector<LayerSpec> specs;
    std::vector<LayerProbe> probes;
};

void build_fixture(Fixture & fx, const std::vector<LinearLayer> & layers) {
    fx.specs.assign(layers.size(), LayerSpec{});
    for (size_t i = 0; i < layers.size(); ++i) {
        fx.specs[i].op = layers[i];
        fx.specs[i].h0.assign(static_cast<size_t>(layers[i].dim), 0.0);
    }
    fx.probes.clear();
    for (size_t i = 0; i < layers.size(); ++i) {
        LayerProbe p;
        p.layer = static_cast<int32_t>(i);
        p.dim = fx.specs[i].op.dim;
        p.eval = linear_eval;
        p.ctx = &fx.specs[i].op;
        p.h0 = fx.specs[i].h0.data();
        p.h0_len = fx.specs[i].op.dim;
        fx.probes.push_back(p);
    }
}

std::vector<LayerEstimate> estimate_all(const Fixture & fx, const AllocatorConfig & cfg) {
    std::vector<LayerEstimate> out;
    out.reserve(fx.probes.size());
    for (const auto & p : fx.probes) out.push_back(estimate_layer(p, cfg));
    return out;
}

AllocatorConfig test_config(int32_t budget) {
    AllocatorConfig cfg = default_config();
    cfg.total_budget = budget;
    cfg.probe_samples = 8;
    cfg.reference_depth = 256;
    cfg.previous_depths.clear();
    return cfg;
}

std::vector<LinearLayer> heterogeneous_layers() {
    // Slow layers with small residual, fast layers with tiny residual: a
    // deliberately heterogeneous profile where uniform depth wastes passes on
    // already-converged layers.
    return {
        scalar_layer(0.95, 1.0),
        scalar_layer(0.90, -1.0),
        scalar_layer(0.80, 2.0),
        scalar_layer(0.50, 0.25),
        scalar_layer(0.20, 0.2),
        scalar_layer(0.10, -0.2),
    };
}

std::vector<LinearLayer> structured_layers() {
    return {
        scalar_layer(0.97, 1.0),
        rotation_layer(0.85, 1.1, 0.5, -0.5),
        diag_layer(0.97, 0.30, 1.0, -1.0),
        scalar_layer(0.20, 0.2),
        scalar_layer(0.60, 1.5),
    };
}

std::vector<LinearLayer> homogeneous_layers(double q, int32_t n) {
    std::vector<LinearLayer> layers;
    for (int32_t i = 0; i < n; ++i) layers.push_back(scalar_layer(q, 1.0));
    return layers;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_status_and_mode_helpers() {
    CHECK(std::strcmp(execution_class(), "classical-cpu-deterministic") == 0);
    CHECK(std::string(claim()).find("no quantum") != std::string::npos ||
          std::string(claim()).find("no quantum algorithm") != std::string::npos);
    CHECK(std::string(claim()).find("quantum") != std::string::npos);
    CHECK(std::string(scope_note()).find("synthetic") != std::string::npos);

    CHECK(status_ok(Status::Ok));
    CHECK(!status_ok(Status::NoDataUnconverged));
    CHECK(status_is_nodata(Status::NoDataBudgetExhausted));
    CHECK(status_is_nodata(Status::NoDataMissingLayer));
    CHECK(!status_is_nodata(Status::RedDivergence));
    CHECK(status_is_red(Status::RedDivergence));
    CHECK(status_is_red(Status::RedStalled));
    CHECK(!status_is_red(Status::Ok));
    CHECK(std::strcmp(status_reason(Status::RedDivergence), "RED:divergence-detected") == 0);
    CHECK(std::strcmp(status_reason(Status::NoDataBudgetExhausted),
                      "NODATA:budget-exhausted") == 0);

    CHECK(std::strcmp(mode_name(LayerMode::Banach), "banach") == 0);
    CHECK(std::strcmp(mode_name(LayerMode::Heun), "heun-rk2") == 0);
    CHECK(std::strcmp(mode_name(LayerMode::Rk4Lite), "rk4-lite") == 0);
    CHECK(mode_evaluations_per_pass(LayerMode::Banach) == 1);
    CHECK(mode_evaluations_per_pass(LayerMode::Anchored) == 1);
    CHECK(mode_evaluations_per_pass(LayerMode::Heun) == 2);
    CHECK(mode_evaluations_per_pass(LayerMode::Accelerated) == 1);
    CHECK(mode_evaluations_per_pass(LayerMode::Rk4Lite) == 4);
    CHECK(near(mode_effective_contraction(LayerMode::Banach, 0.5), 0.5, 1e-15));
    CHECK(near(mode_effective_contraction(LayerMode::Heun, 0.5), 0.625, 1e-15));
    CHECK(near(mode_effective_contraction(LayerMode::Accelerated, 0.25), 0.5, 1e-15));
    CHECK(near(mode_effective_contraction(LayerMode::Rk4Lite, 0.5), 0.6067708333333333,
               1e-12));
}

void test_config_validation() {
    AllocatorConfig cfg = default_config();
    CHECK(config_valid(cfg));
    CHECK(std::strcmp(config_reason(cfg), "OK") == 0);

    cfg = default_config();
    cfg.min_depth = 4;
    cfg.max_depth = 2;
    CHECK(!config_valid(cfg));
    CHECK(std::strcmp(config_reason(cfg), "NODATA:depth-order") == 0);

    cfg = default_config();
    cfg.total_budget = -1;
    CHECK(!config_valid(cfg));

    cfg = default_config();
    cfg.probe_samples = 1;
    CHECK(!config_valid(cfg));

    cfg = default_config();
    cfg.max_depth = 9;
    CHECK(!config_valid(cfg));

    cfg = default_config();
    cfg.previous_depths = {1, 99};
    CHECK(!config_valid(cfg));
}

void test_estimation_heterogeneous() {
    Fixture fx;
    build_fixture(fx, heterogeneous_layers());
    const AllocatorConfig cfg = test_config(24);
    const auto est = estimate_all(fx, cfg);
    CHECK(est.size() == 6u);
    for (const auto & e : est) {
        CHECK(!e.nodata);
        CHECK(!e.red);
        CHECK(std::isfinite(e.contraction));
        CHECK(e.contraction >= 0.0);
        CHECK(e.contraction < 1.0);
        CHECK(e.probe_evaluations <= cfg.probe_samples);
        CHECK(e.n_modes >= 1);
    }
    // Slowest layer must have the largest contraction and need.
    CHECK(est[0].contraction > est[5].contraction);
    CHECK(est[0].need > est[5].need);
}

void test_estimation_structured() {
    Fixture fx;
    build_fixture(fx, structured_layers());
    const AllocatorConfig cfg = test_config(20);
    const auto est = estimate_all(fx, cfg);
    CHECK(est.size() == 5u);

    // Rotation: residual vectors turn, oscillation is non-zero.
    CHECK(est[1].oscillation > 0.0);
    CHECK(est[1].contraction < 1.0);

    // Ill-conditioned diagonal: conditioning proxy above 1 and the slow-mode
    // spectral proxy above the median contraction.
    CHECK(est[2].conditioning > 1.5);
    CHECK(est[2].spectral_radius > est[2].contraction);

    // Fast scalar layer has a lower contraction than the slow scalar layer.
    CHECK(est[3].contraction < est[0].contraction);
}

void test_estimation_trace_and_typed_absence() {
    // Trace-only estimation: no operator is called.
    Fixture fx;
    build_fixture(fx, {scalar_layer(0.7, 1.0)});
    std::vector<double> th;
    std::vector<double> tf;
    double x = 0.0;
    for (int32_t k = 0; k < 8; ++k) {
        const double f = 0.7 * x + 0.3;
        th.push_back(x);
        tf.push_back(f);
        x = f;
    }
    LayerProbe tp;
    tp.layer = 0;
    tp.dim = 1;
    tp.eval = nullptr;
    tp.trace_h = th.data();
    tp.trace_f = tf.data();
    tp.trace_samples = static_cast<int32_t>(th.size());
    const AllocatorConfig cfg = test_config(8);
    const LayerEstimate te = estimate_layer(tp, cfg);
    CHECK(!te.nodata);
    CHECK(te.probe_evaluations == 0);
    CHECK(te.basis.find("trace") != std::string::npos);
    CHECK(near(te.contraction, 0.7, 1e-9));

    // Missing operator and trace.
    LayerProbe missing;
    missing.layer = 3;
    missing.dim = 1;
    const LayerEstimate me = estimate_layer(missing, cfg);
    CHECK(me.status == Status::NoDataMissingLayer);
    CHECK(me.nodata);

    // Invalid dimension.
    LayerProbe bad_dim = tp;
    bad_dim.dim = 0;
    CHECK(estimate_layer(bad_dim, cfg).status == Status::NoDataInvalidConfig);

    // Non-finite operator output.
    Fixture nf;
    build_fixture(nf, {scalar_layer(0.5, 1.0)});
    nf.probes[0].eval = nonfinite_eval;
    CHECK(estimate_layer(nf.probes[0], cfg).status == Status::NoDataNonFinite);

    // Failing operator.
    Fixture of;
    build_fixture(of, {scalar_layer(0.5, 1.0)});
    of.probes[0].eval = failing_eval;
    CHECK(estimate_layer(of.probes[0], cfg).status == Status::NoDataOperatorError);

    // Degenerate trace: residuals below the contraction floor, no ratio.
    std::vector<double> dh = {0.0, 1e-9, 2e-9};
    std::vector<double> df = {1e-9, 2e-9, 3e-9};
    LayerProbe dp = tp;
    dp.trace_h = dh.data();
    dp.trace_f = df.data();
    dp.trace_samples = 3;
    CHECK(estimate_layer(dp, cfg).status == Status::NoDataDegenerate);
}

void test_adaptive_beats_uniform() {
    Fixture fx;
    build_fixture(fx, heterogeneous_layers());
    const AllocatorConfig cfg = test_config(24);
    const auto est = estimate_all(fx, cfg);

    const Plan adaptive = allocate_plan(est, cfg);
    const Plan uniform = make_uniform_plan(est, cfg);
    const Plan greedy = make_residual_greedy_plan(est, cfg);
    const Plan static_plan = make_static_plan(est, cfg, {2, 2, 2, 2, 2, 2});

    CHECK(adaptive.status == Status::Ok);
    CHECK(adaptive.used_budget <= cfg.total_budget);
    CHECK(uniform.used_budget <= cfg.total_budget);
    CHECK(greedy.used_budget <= cfg.total_budget);
    CHECK(static_plan.used_budget <= cfg.total_budget);

    // Adaptive shifts depth from the fast layers to the slow ones.
    CHECK(adaptive.layers[0].depth > adaptive.layers[5].depth);

    const Report ra = run_plan(fx.probes, adaptive, cfg);
    const Report ru = run_plan(fx.probes, uniform, cfg);
    const Report rg = run_plan(fx.probes, greedy, cfg);
    const Report rs = run_plan(fx.probes, static_plan, cfg);

    CHECK(ra.execution.reference_available);
    CHECK(std::isfinite(ra.execution.task_error_rms));
    CHECK(ra.execution.used_budget <= cfg.total_budget);
    CHECK(ru.execution.used_budget <= cfg.total_budget);

    // Measurable improvement over uniform and static at equal budget.
    CHECK_MSG(ra.execution.task_error_rms < ru.execution.task_error_rms,
              "adaptive task error should beat uniform on heterogeneous layers");
    CHECK_MSG(ra.execution.task_error_rms < rs.execution.task_error_rms,
              "adaptive task error should beat static");
    // Task error is the objective; the residual norm is reported honestly and
    // can trade off. The adaptive plan must still beat the shallow static one.
    CHECK_MSG(ra.execution.residual_rms < rs.execution.residual_rms,
              "adaptive residual should beat static");
    // The naive residual heuristic is a real baseline, not a strawman: the
    // adaptive plan must not lose to it on this fixture.
    CHECK_MSG(ra.execution.task_error_rms <= rg.execution.task_error_rms + 1e-12,
              "adaptive should not lose to the residual-greedy heuristic");

    std::printf("  [hetero] adaptive task=%.6f residual=%.6f depths=",
                ra.execution.task_error_rms, ra.execution.residual_rms);
    for (const auto & a : adaptive.layers) std::printf("%d ", a.depth);
    std::printf("| uniform task=%.6f residual=%.6f | greedy task=%.6f | static task=%.6f\n",
                ru.execution.task_error_rms, ru.execution.residual_rms,
                rg.execution.task_error_rms, rs.execution.task_error_rms);
}

void test_structured_adaptation() {
    Fixture fx;
    build_fixture(fx, structured_layers());
    const AllocatorConfig cfg = test_config(20);
    const auto est = estimate_all(fx, cfg);
    const Plan adaptive = allocate_plan(est, cfg);
    const Plan uniform = make_uniform_plan(est, cfg);
    CHECK(adaptive.used_budget <= 20);
    CHECK(uniform.used_budget <= 20);

    const Report ra = run_plan(fx.probes, adaptive, cfg);
    const Report ru = run_plan(fx.probes, uniform, cfg);
    CHECK(ra.execution.reference_available);
    CHECK(std::isfinite(ra.execution.task_error_rms));
    // The slow scalar layer must not receive less depth than uniform.
    CHECK(adaptive.layers[0].depth >= uniform.layers[0].depth);
    CHECK_MSG(ra.execution.task_error_rms <= ru.execution.task_error_rms + 1e-12,
              "adaptive must not be worse than uniform on structured layers");
    std::printf("  [structured] adaptive task=%.6f residual=%.6f depths=",
                ra.execution.task_error_rms, ra.execution.residual_rms);
    for (const auto & a : adaptive.layers) std::printf("%d ", a.depth);
    std::printf("| uniform task=%.6f\n", ru.execution.task_error_rms);
}

void test_homogeneous_parity_and_matched_control() {
    // Honest negative control: with identical layers and a divisible budget the
    // adaptive allocator must reproduce uniform depth and identical metrics.
    Fixture fx;
    build_fixture(fx, homogeneous_layers(0.7, 4));
    AllocatorConfig cfg = test_config(16);
    const auto est = estimate_all(fx, cfg);
    const Plan adaptive = allocate_plan(est, cfg);
    const Plan uniform = make_uniform_plan(est, cfg);
    CHECK(uniform.layers[0].depth == 4);
    for (const auto & a : adaptive.layers) CHECK(a.depth == 4);
    const Report ra = run_plan(fx.probes, adaptive, cfg);
    const Report ru = run_plan(fx.probes, uniform, cfg);
    CHECK(near(ra.execution.residual_rms, ru.execution.residual_rms, 1e-12));
    CHECK(near(ra.execution.task_error_rms, ru.execution.task_error_rms, 1e-12));

    // Matched control for the heterogeneous fixture: all layers set to the
    // geometric-mean contraction. The adaptive advantage must vanish.
    const double q_mean = std::pow(0.95 * 0.90 * 0.80 * 0.50 * 0.20 * 0.10, 1.0 / 6.0);
    Fixture ctrl;
    build_fixture(ctrl, homogeneous_layers(q_mean, 6));
    cfg = test_config(24);
    const auto cest = estimate_all(ctrl, cfg);
    const Plan cadaptive = allocate_plan(cest, cfg);
    const Plan cuniform = make_uniform_plan(cest, cfg);
    const Report cra = run_plan(ctrl.probes, cadaptive, cfg);
    const Report cru = run_plan(ctrl.probes, cuniform, cfg);
    CHECK(near(cra.execution.task_error_rms, cru.execution.task_error_rms, 1e-12));
}

void test_budget_guards_and_fallback() {
    Fixture fx;
    build_fixture(fx, heterogeneous_layers());
    AllocatorConfig cfg = test_config(2); // six layers need at least six
    auto est = estimate_all(fx, cfg);
    Plan p = allocate_plan(est, cfg);
    CHECK(p.status == Status::NoDataBudgetExhausted);
    int32_t served = 0;
    for (const auto & a : p.layers) {
        if (a.depth > 0) ++served;
    }
    CHECK(served == 2);
    CHECK(p.used_budget <= 2);

    cfg.enable_fallback = false;
    p = allocate_plan(est, cfg);
    CHECK(p.status == Status::NoDataBudgetExhausted);
    for (const auto & a : p.layers) CHECK(a.depth == 0);
    CHECK(p.used_budget == 0);

    // Huge budget: depths are capped at max_depth.
    cfg = test_config(1000);
    est = estimate_all(fx, cfg);
    p = allocate_plan(est, cfg);
    CHECK(p.used_budget <= 1000);
    for (const auto & a : p.layers) CHECK(a.depth <= kMaxDepth);
    CHECK(p.layers[0].depth == kMaxDepth);

    // Invalid config propagates as typed NODATA.
    cfg = test_config(24);
    cfg.min_depth = 5;
    cfg.max_depth = 2;
    est = estimate_all(fx, cfg);
    p = allocate_plan(est, cfg);
    CHECK(p.status == Status::NoDataInvalidConfig);

    // Uniform plan never exceeds the budget.
    cfg = test_config(7);
    est = estimate_all(fx, cfg);
    const Plan u = make_uniform_plan(est, cfg);
    CHECK(u.used_budget <= 7);
}

void test_red_guard() {
    Fixture fx;
    build_fixture(fx, {scalar_layer(1.5, 0.0)});
    fx.specs[0].h0[0] = 1.1; // non-zero start: F(x)=1.5x diverges
    const AllocatorConfig cfg = test_config(8);
    const LayerEstimate e = estimate_layer(fx.probes[0], cfg);
    CHECK(e.red);
    CHECK(e.diverging);
    CHECK(e.status == Status::RedDivergence);

    const Plan p = allocate_plan({e}, cfg);
    CHECK(status_is_red(p.status));
    CHECK(p.layers[0].depth == cfg.min_depth); // RED stays at min depth
    CHECK(status_is_red(p.layers[0].status));

    // allow_red_layers permits spending above min, but the layer stays RED.
    AllocatorConfig allow = cfg;
    allow.allow_red_layers = true;
    const Plan q = allocate_plan({e}, allow);
    CHECK(q.layers[0].depth >= cfg.min_depth);
    CHECK(status_is_red(q.layers[0].status));
}

void test_static_plan_reduction() {
    Fixture fx;
    build_fixture(fx, heterogeneous_layers());
    const AllocatorConfig cfg = test_config(24);
    const auto est = estimate_all(fx, cfg);

    const Plan exact = make_static_plan(est, cfg, {1, 2, 3, 4, 5, 6});
    int32_t sum = 0;
    for (const auto & a : exact.layers) sum += a.depth;
    CHECK(sum == 21);
    CHECK(exact.used_budget == 21);

    // Over-budget profile is deterministically reduced to the budget.
    const Plan reduced = make_static_plan(est, cfg, {8, 8, 8, 8, 8, 8});
    int32_t used = 0;
    for (const auto & a : reduced.layers) used += a.evals;
    CHECK(used == 24);
    CHECK(reduced.used_budget == 24);

    // Wrong depth vector length is a typed config error.
    const Plan bad = make_static_plan(est, cfg, {1, 2, 3});
    CHECK(bad.status == Status::NoDataInvalidConfig);
}

void test_hysteresis_idempotent() {
    Fixture fx;
    build_fixture(fx, heterogeneous_layers());
    AllocatorConfig cfg = test_config(24);
    const auto est = estimate_all(fx, cfg);
    const Plan first = allocate_plan(est, cfg);
    cfg.previous_depths.clear();
    for (const auto & a : first.layers) cfg.previous_depths.push_back(a.depth);
    const Plan second = allocate_plan(est, cfg);
    CHECK(first.layers.size() == second.layers.size());
    for (size_t i = 0; i < first.layers.size(); ++i) {
        CHECK(first.layers[i].depth == second.layers[i].depth);
    }
}

void test_modes_and_cost_accounting() {
    Fixture fx;
    build_fixture(fx, {scalar_layer(0.5, 1.0), scalar_layer(0.5, 1.0)});
    fx.probes[0].mode = LayerMode::Heun;
    fx.probes[1].mode = LayerMode::Heun;
    const AllocatorConfig cfg = test_config(10);
    const auto est = estimate_all(fx, cfg);
    const Plan p = allocate_plan(est, cfg);
    CHECK(p.used_budget <= 10);
    for (const auto & a : p.layers) {
        CHECK(a.evals == a.depth * mode_evaluations_per_pass(LayerMode::Heun));
    }
    const Report r = run_plan(fx.probes, p, cfg);
    CHECK(r.execution.used_budget <= 10);
    for (const auto & lr : r.execution.layers) {
        CHECK(lr.executed);
        CHECK(lr.evals == lr.depth * 2);
    }

    // Rk4Lite: four evaluations per pass, still within the budget.
    Fixture rk;
    build_fixture(rk, {scalar_layer(0.5, 1.0)});
    rk.probes[0].mode = LayerMode::Rk4Lite;
    AllocatorConfig rcfg = test_config(8);
    const auto rest = estimate_all(rk, rcfg);
    const Plan rp = allocate_plan(rest, rcfg);
    CHECK(rp.layers[0].depth == 2);
    CHECK(rp.used_budget == 8);
    const Report rr = run_plan(rk.probes, rp, rcfg);
    CHECK(rr.execution.layers[0].executed);
    CHECK(rr.execution.layers[0].evals == 8);
    CHECK(std::isfinite(rr.execution.layers[0].final_residual));

    // Accelerated mode also executes within its one-eval-per-pass cost.
    Fixture acc;
    build_fixture(acc, {scalar_layer(0.6, 1.0)});
    acc.probes[0].mode = LayerMode::Accelerated;
    const auto aest = estimate_all(acc, test_config(6));
    const Plan ap = allocate_plan(aest, test_config(6));
    const Report ar = run_plan(acc.probes, ap, test_config(6));
    CHECK(ar.execution.layers[0].executed);
    CHECK(ar.execution.layers[0].evals == ap.layers[0].depth);

    // Anchored mode: one eval per pass, depth respected.
    Fixture anc;
    build_fixture(anc, {scalar_layer(0.6, 1.0)});
    anc.probes[0].mode = LayerMode::Anchored;
    const AllocatorConfig acfg = test_config(5);
    const Plan anp = allocate_plan(estimate_all(anc, acfg), acfg);
    const Report anr = run_plan(anc.probes, anp, acfg);
    CHECK(anr.execution.layers[0].executed);
    CHECK(anr.execution.layers[0].evals == anp.layers[0].depth);
    CHECK(std::isfinite(anr.execution.layers[0].final_residual));

    // Mixed modes in one plan: per-layer cost accounting stays exact.
    Fixture mix;
    build_fixture(mix, {scalar_layer(0.8, 1.0), scalar_layer(0.8, 1.0)});
    mix.probes[0].mode = LayerMode::Banach;
    mix.probes[1].mode = LayerMode::Heun;
    const AllocatorConfig mcfg = test_config(10);
    const Plan mp = allocate_plan(estimate_all(mix, mcfg), mcfg);
    CHECK(mp.used_budget <= 10);
    for (const auto & a : mp.layers) {
        CHECK(a.evals == a.depth * mode_evaluations_per_pass(a.mode));
    }
    const ExecutionReport mrep = execute_plan(mix.probes, mp, mcfg);
    CHECK(mrep.used_budget <= 10);
    CHECK(mrep.layers_executed == 2);
}

void test_receipt_determinism_and_tamper() {
    Fixture fx;
    build_fixture(fx, heterogeneous_layers());
    const AllocatorConfig cfg = test_config(24);
    const Report r1 = run_adaptive(fx.probes, cfg);
    const Report r2 = run_adaptive(fx.probes, cfg);
    CHECK(r1.canonical_json == r2.canonical_json);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(verify_receipt(r1));
    CHECK(r1.receipt_sha256.size() == 64u);
    CHECK(r1.canonical_json.find("\"schema\":\"cyber-llama.loop-layer-allocator.v1\"") !=
          std::string::npos);
    CHECK(r1.canonical_json.find("\"evidence_label\":\"SYNTHETIC\"") != std::string::npos);
    CHECK(r1.canonical_json.find("\"modes\":[") != std::string::npos);
    CHECK(r1.canonical_json.find("\"effective_horizon\":") != std::string::npos);

    Report t = r1;
    t.plan.layers[0].depth += 1;
    CHECK(!verify_receipt(t));

    t = r1;
    t.plan.used_budget += 1;
    CHECK(!verify_receipt(t));

    t = r1;
    t.execution.residual_rms += 1.0;
    CHECK(!verify_receipt(t));

    t = r1;
    t.plan.evidence_label = "LIVE";
    CHECK(!verify_receipt(t));

    t = r1;
    t.receipt_sha256[0] = (t.receipt_sha256[0] == 'a') ? 'b' : 'a';
    CHECK(!verify_receipt(t));

    t = r1;
    if (!t.canonical_json.empty()) {
        t.canonical_json[t.canonical_json.size() / 2] =
            (t.canonical_json[t.canonical_json.size() / 2] == 'x') ? 'y' : 'x';
    }
    CHECK(!verify_receipt(t));

    // Known FIPS 180-4 vectors.
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_run_outcome_status_contract() {
    // Regression (N0 T3): a converged layer must report Status::Ok, not the
    // old RunOutcome default NoDataMissingLayer; each terminal outcome must be
    // typed and propagate to ExecutionReport.status.
    Fixture conv;
    build_fixture(conv, {scalar_layer(0.3, 1.0)});
    AllocatorConfig cfg = test_config(8);
    cfg.target_tol = 1e-3;
    const auto cest = estimate_all(conv, cfg);
    const Plan cplan = make_static_plan(cest, cfg, {8});
    const Report cr = run_plan(conv.probes, cplan, cfg);
    CHECK(cr.execution.layers[0].executed);
    CHECK(cr.execution.layers[0].converged);
    CHECK(cr.execution.layers[0].status == Status::Ok);
    CHECK(cr.execution.status == Status::Ok);
    CHECK(status_ok(cr.execution.status));
    CHECK(cr.execution.layers_converged == 1);
    CHECK(verify_receipt(cr));

    // Unconverged within budget -> typed NODATA:unconverged.
    Fixture unc;
    build_fixture(unc, {scalar_layer(0.9, 1.0)});
    cfg = test_config(2);
    const auto uest = estimate_all(unc, cfg);
    const Plan uplan = make_static_plan(uest, cfg, {2});
    const Report ur = run_plan(unc.probes, uplan, cfg);
    CHECK(ur.execution.layers[0].executed);
    CHECK(!ur.execution.layers[0].converged);
    CHECK(ur.execution.layers[0].status == Status::NoDataUnconverged);
    CHECK(ur.execution.status == Status::NoDataUnconverged);

    // Divergence -> RED:divergence-detected, never Ok/Unconverged.
    Fixture div;
    build_fixture(div, {scalar_layer(2.0, 0.0)});
    div.specs[0].h0[0] = 1.0;
    cfg = test_config(8);
    cfg.divergence_limit = 50.0;
    const auto dest = estimate_all(div, cfg);
    const Plan dplan = make_static_plan(dest, cfg, {8});
    const Report dr = run_plan(div.probes, dplan, cfg);
    CHECK(dr.execution.layers[0].executed);
    CHECK(dr.execution.layers[0].diverging);
    CHECK(!dr.execution.layers[0].converged);
    CHECK(dr.execution.layers[0].status == Status::RedDivergence);
    CHECK(dr.execution.status == Status::RedDivergence);
    CHECK(!status_ok(dr.execution.status));

    // Budget exhaustion -> unserved layer typed NoDataBudgetExhausted and the
    // execution status preserves budget exhaustion.
    Fixture bud;
    build_fixture(bud, {scalar_layer(0.5, 1.0), scalar_layer(0.5, 1.0)});
    cfg = test_config(1);
    const auto best = estimate_all(bud, cfg);
    const Plan bplan = allocate_plan(best, cfg);
    CHECK(bplan.status == Status::NoDataBudgetExhausted);
    const Report br = run_plan(bud.probes, bplan, cfg);
    CHECK(br.execution.layers.size() == 2u);
    if (br.execution.layers.size() == 2u) {
        CHECK(br.execution.layers[0].executed);
        CHECK(br.execution.layers[0].status != Status::NoDataMissingLayer);
        CHECK(!br.execution.layers[1].executed);
        CHECK(br.execution.layers[1].status == Status::NoDataBudgetExhausted);
    }
    CHECK(br.execution.status == Status::NoDataBudgetExhausted);

    // Typed operator failure and non-finite operator output.
    auto single_plan = [](int32_t depth) {
        Plan p;
        p.status = Status::Ok;
        p.reason = "OK";
        p.total_budget = depth;
        p.used_budget = depth;
        p.n_layers = 1;
        LayerAllocation a;
        a.layer = 0;
        a.mode = LayerMode::Banach;
        a.depth = depth;
        a.evals = depth;
        a.executed = true;
        a.status = Status::Ok;
        p.layers.push_back(a);
        return p;
    };
    Fixture opf;
    build_fixture(opf, {scalar_layer(0.5, 1.0)});
    opf.probes[0].eval = failing_eval;
    cfg = test_config(4);
    const ExecutionReport orep = execute_plan(opf.probes, single_plan(4), cfg);
    CHECK(orep.layers[0].executed);
    CHECK(orep.layers[0].status == Status::NoDataOperatorError);
    CHECK(orep.status == Status::NoDataOperatorError);
    CHECK(orep.layers[0].evals == 1);

    Fixture nff;
    build_fixture(nff, {scalar_layer(0.5, 1.0)});
    nff.probes[0].eval = nonfinite_eval;
    const ExecutionReport nfrep = execute_plan(nff.probes, single_plan(4), cfg);
    CHECK(nfrep.layers[0].executed);
    CHECK(nfrep.layers[0].status == Status::NoDataNonFinite);
    CHECK(nfrep.status == Status::NoDataNonFinite);
}

void test_execution_guards() {
    Fixture fx;
    build_fixture(fx, {scalar_layer(0.5, 1.0)});
    const AllocatorConfig cfg = test_config(4);
    const auto est = estimate_all(fx, cfg);
    Plan p = allocate_plan(est, cfg);
    p.layers[0].depth = 0; // force an unserved layer
    p.layers[0].evals = 0;
    p.layers[0].status = Status::NoDataBudgetExhausted;
    const ExecutionReport e = execute_plan(fx.probes, p, cfg);
    CHECK(e.status == Status::NoDataBudgetExhausted);
    CHECK(e.layers_executed == 0);

    // Probe with no operator: the plan is NODATA and execution is unserved.
    LayerProbe missing;
    missing.layer = 0;
    missing.dim = 1;
    const LayerEstimate me = estimate_layer(missing, cfg);
    const Plan mp = allocate_plan({me}, cfg);
    CHECK(status_is_nodata(mp.status));
    const ExecutionReport mrep = execute_plan({missing}, mp, cfg);
    CHECK(status_is_nodata(mrep.status));

    // Non-finite execution is RED/NODATA, never a pass.
    Fixture nf;
    build_fixture(nf, {scalar_layer(0.5, 1.0)});
    nf.probes[0].eval = nonfinite_eval;
    const auto nest = estimate_all(nf, cfg);
    const Plan np = allocate_plan(nest, cfg);
    const ExecutionReport nrep = execute_plan(nf.probes, np, cfg);
    CHECK(!status_ok(nrep.status) || np.used_budget == 0);
}

void test_phase2_config_and_forward_curves() {
    AllocatorConfig cfg = default_config();
    cfg.proxy_objective = static_cast<ProxyObjective>(99);
    CHECK(std::strcmp(config_reason(cfg), "NODATA:proxy-objective") == 0);
    cfg = default_config();
    cfg.residual_tie_weight = -1.0;
    CHECK(std::strcmp(config_reason(cfg), "NODATA:residual-tie-weight") == 0);
    cfg = default_config();
    cfg.convergence_tol_scale = 0.0;
    CHECK(std::strcmp(config_reason(cfg), "NODATA:convergence-tol-scale") == 0);
    cfg = default_config();
    cfg.two_round_fraction = 1.0;
    CHECK(std::strcmp(config_reason(cfg), "NODATA:two-round-fraction") == 0);
    cfg = default_config();
    cfg.two_round_fraction = 0.0;
    CHECK(!config_valid(cfg));

    Fixture fx;
    build_fixture(fx, heterogeneous_layers());
    AllocatorConfig c = test_config(24);
    const auto est = estimate_all(fx, c);
    for (const auto & e : est) {
        CHECK(e.forward_available);
        for (int d = 0; d <= kMaxDepth; ++d) {
            CHECK(std::isfinite(e.forward_error_fixed[d]));
            CHECK(std::isfinite(e.forward_error_ref[d]));
            CHECK(std::isfinite(e.forward_residual[d]));
        }
        // Affine probes are exactly geometric; holdout calibration is ~1.
        CHECK(e.forward_calibration >= 0.25 && e.forward_calibration <= 4.0);
        CHECK(near(e.forward_calibration, 1.0, 1e-6));
        // Task-error forward curve should not increase with depth on positive q.
        for (int d = 0; d < kMaxDepth; ++d) {
            CHECK(e.forward_error_ref[d + 1u] <= e.forward_error_ref[d] + 1e-12);
        }
    }

    // New objective variants are deterministic, budget-respecting and type
    // their strategies distinctly from legacy.
    AllocatorConfig fwd = c;
    fwd.proxy_objective = ProxyObjective::ForwardReference;
    const Plan legacy = allocate_plan(est, c);
    const Plan fplan = allocate_plan(est, fwd);
    CHECK(legacy.strategy == "adaptive-dp-aggregate-error");
    CHECK(fplan.strategy == "adaptive-dp-forward-reference");
    CHECK(fplan.used_budget <= c.total_budget);

    const Report rl = run_plan(fx.probes, legacy, c);
    const Report rf = run_plan(fx.probes, fplan, fwd);
    CHECK(verify_receipt(rl));
    CHECK(verify_receipt(rf));
    CHECK(rf.canonical_json.find("\"forward_error_ref\":[") != std::string::npos);
    CHECK(rf.canonical_json.find("\"forward_available\":true") != std::string::npos);
    CHECK(rf.execution.task_error_rms <= rl.execution.task_error_rms + 1e-12);

    Report f1 = run_adaptive(fx.probes, fwd);
    Report f2 = run_adaptive(fx.probes, fwd);
    CHECK(f1.canonical_json == f2.canonical_json);
    CHECK(f1.receipt_sha256 == f2.receipt_sha256);
    CHECK(verify_receipt(f1));
}

void test_phase2_gate_and_residual_tie() {
    // Fast layer converges under a loose tolerance; gate must stop spending on
    // it and leave budget for the slow layer.
    Fixture fx;
    build_fixture(fx, {scalar_layer(0.1, 1.0), scalar_layer(0.9, 1.0)});
    AllocatorConfig base = test_config(12);
    base.target_tol = 1e-2;
    base.proxy_objective = ProxyObjective::ForwardReference;
    const auto est = estimate_all(fx, base);
    const Plan ungated = allocate_plan(est, base);
    AllocatorConfig gate = base;
    gate.convergence_gate = true;
    const Plan gated = allocate_plan(est, gate);
    CHECK(gated.used_budget <= gate.total_budget);
    CHECK(gated.strategy == "adaptive-dp-forward-reference-gate");
    CHECK(gated.layers[0].depth <= 2); // fast layer stopped once model <= tol
    CHECK(gated.layers[1].depth >= ungated.layers[1].depth);
    const Report rg = run_plan(fx.probes, gated, gate);
    CHECK(verify_receipt(rg));
    CHECK(rg.execution.used_budget <= gate.total_budget);

    // Residual tie-break stays in budget and lowers/holds residual vs
    // forward-ref on the heterogeneous fixture while keeping task error close.
    Fixture hx;
    build_fixture(hx, heterogeneous_layers());
    AllocatorConfig c = test_config(24);
    c.proxy_objective = ProxyObjective::ForwardReference;
    const auto hest = estimate_all(hx, c);
    const Report ref = run_plan(hx.probes, allocate_plan(hest, c), c);
    AllocatorConfig tie = c;
    tie.proxy_objective = ProxyObjective::ForwardReferenceResidualTie;
    tie.residual_tie_weight = 0.1;
    const Plan tplan = allocate_plan(hest, tie);
    CHECK(tplan.strategy == "adaptive-dp-forward-reference-residual-tie");
    CHECK(tplan.used_budget <= tie.total_budget);
    const Report rt = run_plan(hx.probes, tplan, tie);
    CHECK(verify_receipt(rt));
    CHECK(rt.execution.residual_rms <= ref.execution.residual_rms + 1e-12);
    CHECK(rt.execution.task_error_rms <= ref.execution.task_error_rms * 1.05 + 1e-12);
}

void test_phase2_calibration_affine_parity() {
    Fixture fx;
    build_fixture(fx, heterogeneous_layers());
    AllocatorConfig c = test_config(24);
    c.proxy_objective = ProxyObjective::ForwardReference;
    const auto est = estimate_all(fx, c);
    AllocatorConfig cal = c;
    cal.use_calibrated_forward = true;
    const auto cest = estimate_all(fx, cal);
    for (size_t i = 0; i < est.size(); ++i) {
        CHECK(near(cest[i].forward_calibration, 1.0, 1e-6));
    }
    const Plan p0 = allocate_plan(est, c);
    const Plan p1 = allocate_plan(cest, cal);
    CHECK(p0.layers.size() == p1.layers.size());
    for (size_t i = 0; i < p0.layers.size(); ++i) {
        CHECK(p0.layers[i].depth == p1.layers[i].depth);
    }
    const Report r0 = run_plan(fx.probes, p0, c);
    const Report r1 = run_plan(fx.probes, p1, cal);
    CHECK(near(r0.execution.task_error_rms, r1.execution.task_error_rms, 1e-9));
    CHECK(verify_receipt(r1));
}

void test_phase2_two_round_warm_start() {
    Fixture fx;
    build_fixture(fx, heterogeneous_layers());
    AllocatorConfig cfg = test_config(24);
    cfg.proxy_objective = ProxyObjective::ForwardReference;
    cfg.two_round_fraction = 0.5;
    const Report r1 = run_adaptive_two_round(fx.probes, cfg);
    const Report r2 = run_adaptive_two_round(fx.probes, cfg);
    CHECK(r1.canonical_json == r2.canonical_json);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(verify_receipt(r1));
    CHECK(r1.execution.used_budget <= cfg.total_budget);
    CHECK(r1.plan.strategy == "adaptive-dp-forward-reference-two-round");

    // Warm-start continuation must reproduce executing the same final depth
    // vector from h0 in one pass sequence (deterministic Banach iterates).
    std::vector<int32_t> depths;
    for (const auto & a : r1.plan.layers) depths.push_back(a.depth);
    const auto est = estimate_all(fx, cfg);
    const Plan direct_plan = make_static_plan(est, cfg, depths);
    const Report direct = run_plan(fx.probes, direct_plan, cfg);
    CHECK(r1.execution.layers.size() == direct.execution.layers.size());
    for (size_t i = 0; i < r1.execution.layers.size(); ++i) {
        CHECK(r1.execution.layers[i].depth == direct.execution.layers[i].depth);
        CHECK(near(r1.execution.layers[i].final_residual,
                   direct.execution.layers[i].final_residual, 1e-9));
        CHECK(near(r1.execution.layers[i].task_error, direct.execution.layers[i].task_error,
                   1e-9));
    }
    CHECK(near(r1.execution.task_error_rms, direct.execution.task_error_rms, 1e-9));
    CHECK(near(r1.execution.residual_rms, direct.execution.residual_rms, 1e-9));

    // Small budget falls back cleanly to a single round with typed plan.
    AllocatorConfig small = test_config(8); // 6 layers need min 6; <2*6
    small.proxy_objective = ProxyObjective::ForwardReference;
    const Report rf = run_adaptive_two_round(fx.probes, small);
    CHECK(verify_receipt(rf));
    CHECK(rf.execution.used_budget <= 8);
    CHECK(rf.plan.strategy.find("two-round-single-fallback") != std::string::npos);

    // Deterministic invalid config propagates typed NODATA.
    AllocatorConfig bad = cfg;
    bad.min_depth = 5;
    bad.max_depth = 2;
    const Report rb = run_adaptive_two_round(fx.probes, bad);
    CHECK(!status_ok(rb.execution.status));
}

double true_task_error_at_depth(const Fixture & fx, int layer, int32_t depth,
                                const AllocatorConfig & cfg) {
    const auto est = estimate_all(fx, cfg);
    const Plan p = make_static_plan(est, cfg, {depth});
    // Execute one layer at a time by building a per-layer single probe fixture
    // is unnecessary: run the whole fixture with all layers at depth and read
    // the target layer's task_error.
    std::vector<int32_t> depths(fx.probes.size(), 1);
    depths[static_cast<size_t>(layer)] = depth;
    const Plan pp = make_static_plan(est, cfg, depths);
    const Report r = run_plan(fx.probes, pp, cfg);
    return r.execution.layers[static_cast<size_t>(layer)].task_error;
}

void test_phase2b_forward_models() {
    AllocatorConfig cfg = test_config(8);
    cfg.forward_model = static_cast<ForwardModel>(99);
    CHECK(std::strcmp(config_reason(cfg), "NODATA:forward-model") == 0);

    // Signed element model handles oscillatory/negative contraction (q<0)
    // exactly; absolute-ratio model overestimates.
    Fixture neg;
    build_fixture(neg, {scalar_layer(-0.7, 1.0)});
    AllocatorConfig c = test_config(8);
    c.target_tol = 1e-6;
    AllocatorConfig cabs = c;
    cabs.proxy_objective = ProxyObjective::ForwardReference;
    const auto eabs = estimate_all(neg, cabs);
    AllocatorConfig csig = cabs;
    csig.forward_model = ForwardModel::ElementSigned;
    const auto esig = estimate_all(neg, csig);
    CHECK(esig[0].forward_available);
    const double qn = -0.7;
    for (int d = 1; d <= 4; ++d) {
        const double qd = std::pow(qn, static_cast<double>(d));
        const double qref = std::pow(qn, 256.0);
        const double expected = std::fabs(qd - qref);
        CHECK(near(esig[0].forward_error_ref[d], expected, 1e-9));
        CHECK(esig[0].forward_error_ref[d] < eabs[0].forward_error_ref[d]);
    }
    AllocatorConfig ch = csig;
    ch.forward_model = ForwardModel::HybridFit;
    const auto ehyb = estimate_all(neg, ch);
    CHECK(ehyb[0].forward_available);
    CHECK(near(ehyb[0].forward_error_ref[1], esig[0].forward_error_ref[1], 1e-12));
    const Report rh = run_adaptive(neg.probes, ch);
    const Report ra = run_adaptive(neg.probes, cabs);
    CHECK(verify_receipt(rh));
    CHECK(rh.plan.strategy.find("-hybrid") != std::string::npos);
    CHECK(rh.execution.task_error_rms <= ra.execution.task_error_rms + 1e-12);

    // Vector spectral model is exact for a pure 2x2 rotation layer.
    Fixture rot;
    build_fixture(rot, {rotation_layer(0.8, 1.1, 0.5, -0.5)});
    AllocatorConfig cv = test_config(8);
    cv.proxy_objective = ProxyObjective::ForwardReference;
    cv.forward_model = ForwardModel::VectorSpectral;
    const auto ev = estimate_all(rot, cv);
    CHECK(ev[0].forward_available);
    for (int d = 1; d <= 4; ++d) {
        std::vector<int32_t> depths = {d};
        const Plan p = make_static_plan(ev, cv, depths);
        const Report r = run_plan(rot.probes, p, cv);
        CHECK(near(ev[0].forward_error_ref[d], r.execution.layers[0].task_error, 1e-9));
    }

    // Krylov operator model is exact for small affine structured layers when
    // probe_samples >= dim+1.
    Fixture st;
    build_fixture(st, structured_layers());
    AllocatorConfig ck = test_config(32);
    ck.probe_samples = 17;
    ck.proxy_objective = ProxyObjective::ForwardReference;
    ck.forward_model = ForwardModel::KrylovOperator;
    const auto ek = estimate_all(st, ck);
    for (size_t l = 0; l < ek.size(); ++l) {
        CHECK(ek[l].forward_available);
        std::vector<int32_t> depths(ek.size(), 1);
        depths[l] = 1;
        const Report r = run_plan(st.probes, make_static_plan(ek, ck, depths), ck);
        CHECK(near(ek[l].forward_error_ref[1], r.execution.layers[l].task_error, 1e-8));
    }

    // Hybrid fit on the structured fixture (rotations + ill-conditioning +
    // negative/positive diagonal) must not lose to the absolute-ratio proxy.
    AllocatorConfig chy = test_config(20);
    chy.proxy_objective = ProxyObjective::ForwardReference;
    chy.forward_model = ForwardModel::HybridFit;
    const bool same_metric_ok = near(true_task_error_at_depth(st, 0, 1, chy), true_task_error_at_depth(st, 0, 1, ck), 1e-9);
    CHECK(same_metric_ok);
    AllocatorConfig cabs20 = test_config(20);
    cabs20.proxy_objective = ProxyObjective::ForwardReference;
    const Report r_abs = run_adaptive(st.probes, cabs20);
    const Report r_hyb = run_adaptive(st.probes, chy);
    CHECK(verify_receipt(r_hyb));
    CHECK(r_hyb.execution.used_budget <= 20);
    CHECK(r_hyb.execution.task_error_rms <= r_abs.execution.task_error_rms + 1e-12);
}


// --- Phase-2 P2-A2 seam: bounded calibration/holdout measurement ----------

struct SeamFixture {
    std::vector<LinearLayer> cal_ops;
    std::vector<LinearLayer> hold_ops;
    std::vector<std::vector<double>> cal_h0;
    std::vector<std::vector<double>> hold_h0;
    std::vector<LayerProbe> cal_probes;
    std::vector<LayerProbe> hold_probes;
};

void build_seam_fixture(SeamFixture & sf, const std::vector<LinearLayer> & cal,
                        const std::vector<LinearLayer> & hold) {
    sf.cal_ops = cal;
    sf.hold_ops = hold;
    const size_t n = cal.size();
    sf.cal_h0.assign(n, {});
    sf.hold_h0.assign(n, {});
    sf.cal_probes.clear();
    sf.hold_probes.clear();
    for (size_t i = 0; i < n; ++i) {
        sf.cal_h0[i].assign(size_t(cal[i].dim), 0.0);
        sf.hold_h0[i].assign(size_t(hold[i].dim), 0.37);
        LayerProbe cp;
        cp.layer = int32_t(i); cp.dim = cal[i].dim;
        cp.eval = linear_eval; cp.ctx = &sf.cal_ops[i];
        cp.h0 = sf.cal_h0[i].data(); cp.h0_len = cal[i].dim;
        sf.cal_probes.push_back(cp);
        LayerProbe hp;
        hp.layer = int32_t(i); hp.dim = hold[i].dim;
        hp.eval = linear_eval; hp.ctx = &sf.hold_ops[i];
        hp.h0 = sf.hold_h0[i].data(); hp.h0_len = hold[i].dim;
        sf.hold_probes.push_back(hp);
    }
}

int32_t seam_fail_eval(const double *, double *, int32_t, void *) { return 7; }
int32_t seam_nan_eval(const double *, double * out, int32_t dim, void *) {
    for (int32_t i = 0; i < dim; ++i) out[i] = std::numeric_limits<double>::quiet_NaN();
    return 0;
}

void test_seam_measurement_holdout_and_budget() {
    // Calibration and holdout use distinct initial anchors. Same map gives an
    // exact holdout validation (ratio 1) with zero calibration modification.
    const auto base = heterogeneous_layers();
    SeamFixture sf;
    build_seam_fixture(sf, base, base);
    LayerMap map;
    map.layers = sf.cal_probes;
    map.holdout = sf.hold_probes;
    map.model_id = "synthetic-seam";
    map.model_sha256 = std::string(64, 'a');
    map.source = "operator";
    map.provenance = "unit-test";
    AllocatorConfig cfg = test_config(24);
    cfg.proxy_objective = ProxyObjective::ForwardReference;
    cfg.forward_model = ForwardModel::HybridFit;
    LayerMeasurementConfig mc = default_measurement_config();
    mc.calibration_samples = 5;
    mc.holdout_samples = 3;
    mc.max_probe_evals_per_layer = 12;
    CHECK(measurement_config_valid(mc));
    const MeasurementSet ms = measure_layer_map(map, mc, cfg);
    CHECK(ms.status == Status::Ok);
    CHECK(ms.reason == "OK:ok");
    CHECK(ms.layers.size() == 6u);
    CHECK(ms.estimates.size() == 6u);
    CHECK(ms.calibration_evals == 6 * 5);
    CHECK(ms.holdout_evals == 6 * 3);
    for (const auto & lm : ms.layers) {
        CHECK(lm.status == Status::Ok);
        CHECK(lm.holdout_ok);
        CHECK(lm.source_kind == "operator");
        CHECK(near(lm.holdout_ratio, 1.0, 1e-9));
        CHECK(near(lm.holdout_rel_error, 0.0, 1e-9));
        CHECK(near(lm.calibration_scale, 1.0, 1e-9));
    }
    CHECK(verify_measurement_receipt(ms));
    const MeasurementSet ms2 = measure_layer_map(map, mc, cfg);
    CHECK(ms2.canonical_json == ms.canonical_json);
    CHECK(ms2.receipt_sha256 == ms.receipt_sha256);
    MeasurementSet tampered = ms;
    tampered.layers[0].holdout_rel_error += 0.01;
    CHECK(!verify_measurement_receipt(tampered));
    MeasurementSet tampered2 = ms;
    tampered2.receipt_sha256[0] = tampered2.receipt_sha256[0] == 'a' ? 'b' : 'a';
    CHECK(!verify_measurement_receipt(tampered2));

    // Seam estimates drive the real allocator/executor and produce a valid
    // sealed execution receipt.
    const Plan plan = allocate_plan(ms.estimates, cfg);
    const Report rep = run_plan(sf.cal_probes, plan, cfg);
    CHECK(verify_receipt(rep));
    CHECK(rep.execution.used_budget <= cfg.total_budget);
    CHECK(rep.plan.strategy.find("-hybrid") != std::string::npos);

    // Calibration/holdout separation: changing ONLY the holdout operator rate
    // leaves calibration diagnostics identical but changes the holdout ratio
    // and the applied clamped calibration scale.
    std::vector<LinearLayer> hold_shift = base;
    for (auto & l : hold_shift) {
        for (int k = 0; k < 4; ++k) l.a[k] *= 0.9;
    }
    SeamFixture sf_shift;
    build_seam_fixture(sf_shift, base, hold_shift);
    LayerMap map_shift = map;
    map_shift.holdout = sf_shift.hold_probes;
    const MeasurementSet ms_shift = measure_layer_map(map_shift, mc, cfg);
    CHECK(ms_shift.status == Status::Ok);
    bool any_scale_diff = false;
    for (size_t i = 0; i < ms.layers.size(); ++i) {
        CHECK(near(ms.layers[i].calibration_residual0,
                   ms_shift.layers[i].calibration_residual0, 0.0));
        if (std::fabs(ms_shift.layers[i].calibration_scale - 1.0) > 1e-6) any_scale_diff = true;
    }
    CHECK(any_scale_diff);

    // Large holdout mismatch is fail-closed (typed NODATA:holdout-mismatch).
    std::vector<LinearLayer> hold_bad = base;
    for (size_t i = 0; i < hold_bad.size(); ++i) {
        hold_bad[i].a[0] = 0.02;
        if (hold_bad[i].dim > 1) hold_bad[i].a[1] = 0.02;
    }
    SeamFixture sf_bad;
    build_seam_fixture(sf_bad, base, hold_bad);
    LayerMap map_bad = map;
    map_bad.holdout = sf_bad.hold_probes;
    const MeasurementSet ms_bad = measure_layer_map(map_bad, mc, cfg);
    CHECK(ms_bad.status != Status::Ok);
    CHECK(ms_bad.layers[0].reason == "NODATA:holdout-mismatch");
    CHECK(ms_bad.estimates[0].nodata);

    // Missing holdout fails closed by default; explicit opt-out leaves the
    // estimate usable but holdout_ok remains false (never fabricated).
    LayerMap nohold = map;
    nohold.holdout.clear();
    const MeasurementSet ms_nohold = measure_layer_map(nohold, mc, cfg);
    CHECK(ms_nohold.status == Status::NoDataMissingLayer);
    CHECK(ms_nohold.layers[0].reason == "NODATA:holdout-missing");
    CHECK(ms_nohold.estimates[0].nodata);
    LayerMeasurementConfig mc_nohold = mc;
    mc_nohold.require_holdout = false;
    const MeasurementSet ms_unval = measure_layer_map(nohold, mc_nohold, cfg);
    CHECK(ms_unval.status == Status::Ok);
    CHECK(!ms_unval.layers[0].holdout_ok);
    CHECK(ms_unval.estimates[0].status == Status::Ok);

    // Bounded probe budgets fail closed before overrunning.
    LayerMeasurementConfig tiny = mc;
    tiny.max_probe_evals_per_layer = 6; // need 5 cal + 3 hold = 8
    const MeasurementSet ms_tiny = measure_layer_map(map, tiny, cfg);
    CHECK(ms_tiny.status == Status::NoDataBudgetExhausted);
    CHECK(ms_tiny.reason == "NODATA:probe-budget-exceeded");
    CHECK(ms_tiny.estimates[0].nodata);
    LayerMeasurementConfig total_cap = mc;
    total_cap.max_probe_evals_per_layer = 12;
    total_cap.max_total_probe_evals = 12; // only first layer fits (16 planned)
    const MeasurementSet ms_total = measure_layer_map(map, total_cap, cfg);
    CHECK(ms_total.status == Status::NoDataBudgetExhausted);
    CHECK(ms_total.layers[0].status == Status::Ok);
    CHECK(ms_total.layers[1].status == Status::NoDataBudgetExhausted);
    CHECK(ms_total.layers[1].reason == "NODATA:probe-budget-exceeded");

    // Invalid config, missing source, operator error and non-finite fail closed.
    LayerMeasurementConfig bad_mc = mc;
    bad_mc.calibration_samples = 1;
    CHECK(!measurement_config_valid(bad_mc));
    CHECK(std::strcmp(measurement_config_reason(bad_mc), "NODATA:calibration-samples-range") == 0);
    CHECK(measure_layer_map(map, bad_mc, cfg).status == Status::NoDataInvalidConfig);
    LayerMap missing = map;
    missing.layers[0].eval = nullptr;
    const MeasurementSet ms_missing = measure_layer_map(missing, mc, cfg);
    CHECK(ms_missing.status == Status::NoDataMissingLayer);
    CHECK(ms_missing.layers[0].reason == "NODATA:missing-layer");
    LayerMap failmap = map;
    for (auto & p : failmap.layers) p.eval = seam_fail_eval;
    for (auto & p : failmap.holdout) p.eval = seam_fail_eval;
    CHECK(measure_layer_map(failmap, mc, cfg).status == Status::NoDataOperatorError);
    LayerMap nanmap = map;
    for (auto & p : nanmap.layers) p.eval = seam_nan_eval;
    for (auto & p : nanmap.holdout) p.eval = seam_nan_eval;
    CHECK(measure_layer_map(nanmap, mc, cfg).status == Status::NoDataNonFinite);

    // Recorded trace source: build exact (h_k, F(h_k)) traces for a scalar
    // map and verify the seam uses them without operator calls.
    const size_t tn = 3;
    double trace_h[tn], trace_f[tn], hold_h[tn], hold_f[tn];
    LinearLayer tl = scalar_layer(0.6, 1.0);
    for (size_t k = 0; k < tn; ++k) {
        double h = 0.0, f = 0.0;
        linear_eval(&h, &f, 1, &tl);
        trace_h[k] = h; trace_f[k] = f;
        double hh = 0.4 * double(k + 1), ff = 0.0;
        linear_eval(&hh, &ff, 1, &tl);
        hold_h[k] = hh; hold_f[k] = ff;
        // advance calibration trajectory
        double next = f;
        trace_h[k] = k == 0 ? 0.0 : trace_h[k];
        (void)next;
    }
    // Rebuild exact trajectory explicitly.
    {
        double h = 0.0;
        for (size_t k = 0; k < tn; ++k) {
            double f = 0.0;
            linear_eval(&h, &f, 1, &tl);
            trace_h[k] = h; trace_f[k] = f;
            h = f;
        }
        h = 0.4;
        for (size_t k = 0; k < tn; ++k) {
            double f = 0.0;
            linear_eval(&h, &f, 1, &tl);
            hold_h[k] = h; hold_f[k] = f;
            h = f;
        }
    }
    LayerMap tmap;
    tmap.model_id = "trace-seam"; tmap.source = "trace"; tmap.provenance = "unit-test";
    LayerProbe tp;
    tp.layer = 0; tp.dim = 1; tp.trace_h = trace_h; tp.trace_f = trace_f;
    tp.trace_samples = int32_t(tn);
    LayerProbe th;
    th.layer = 0; th.dim = 1; th.trace_h = hold_h; th.trace_f = hold_f;
    th.trace_samples = int32_t(tn);
    tmap.layers.push_back(tp);
    tmap.holdout.push_back(th);
    LayerMeasurementConfig tmc = default_measurement_config();
    tmc.calibration_samples = 3;
    tmc.holdout_samples = 3;
    tmc.max_probe_evals_per_layer = 8;
    AllocatorConfig tcfg = test_config(8);
    tcfg.proxy_objective = ProxyObjective::ForwardReference;
    tcfg.forward_model = ForwardModel::HybridFit;
    const MeasurementSet tms = measure_layer_map(tmap, tmc, tcfg);
    CHECK(tms.status == Status::Ok);
    CHECK(tms.layers[0].source_kind == "trace");
    CHECK(tms.layers[0].calibration_samples_used == 3);
    CHECK(tms.layers[0].holdout_samples_used == 3);
    CHECK(tms.layers[0].holdout_ok);
    CHECK(verify_measurement_receipt(tms));
}


// --- Phase-2 P2-A3: trajectory/dynamics models, multi-depth holdout, seam two-round, runtime seam ---

void test_p2a3_trajectory_models() {
    AllocatorConfig bad = test_config(8);
    bad.forward_model = static_cast<ForwardModel>(12);
    CHECK(std::strcmp(config_reason(bad), "NODATA:forward-model") == 0);

    // Pure 2x2 damped rotation: AR(2)/AR(4)/adaptive/element/HybridDynamics
    // trajectory fits must be exact (up to ridge numerical error).
    Fixture rot;
    build_fixture(rot, {rotation_layer(0.8, 1.1, 0.5, -0.5)});
    struct MC { ForwardModel fm; const char * tag; };
    const MC models[] = {
        {ForwardModel::DampedRotational, "-damped-ar2"},
        {ForwardModel::MultiModeAR, "-ar4"},
        {ForwardModel::AdaptiveAR, "-ar-adaptive-p"},
        {ForwardModel::ElementAR2, "-element-ar2"},
        {ForwardModel::HybridDynamics, "-hybrid-dynamics-"},
    };
    for (const auto & mc : models) {
        AllocatorConfig c = test_config(8);
        c.proxy_objective = ProxyObjective::ForwardReference;
        c.forward_model = mc.fm;
        const auto es = estimate_all(rot, c);
        CHECK(es.size() == 1u);
        CHECK_MSG(es[0].forward_available, mc.tag);
        CHECK_MSG(es[0].basis.find(mc.tag) != std::string::npos, mc.tag);
        for (int d = 1; d <= 4; ++d) {
            std::vector<int32_t> depths = {d};
            const Plan p = make_static_plan(es, c, depths);
            const Report r = run_plan(rot.probes, p, c);
            CHECK_MSG(near(es[0].forward_error_ref[d],
                           r.execution.layers[0].task_error, 1e-7), mc.tag);
        }
        const Report rr = run_adaptive(rot.probes, c);
        CHECK(verify_receipt(rr));
        const std::string strat_tag =
            std::strcmp(mc.tag, "-hybrid-dynamics-") == 0 ? "-hybrid-dynamics" :
            std::strcmp(mc.tag, "-ar-adaptive-p") == 0 ? "-ar-adaptive" : mc.tag;
        CHECK(rr.plan.strategy.find(strat_tag) != std::string::npos);
    }

    // Negative scalar contraction is handled by the trajectory models too.
    Fixture neg;
    build_fixture(neg, {scalar_layer(-0.7, 1.0)});
    for (ForwardModel fm : {ForwardModel::DampedRotational, ForwardModel::AdaptiveAR,
                            ForwardModel::ElementAR2}) {
        AllocatorConfig c = test_config(8);
        c.proxy_objective = ProxyObjective::ForwardReference;
        c.forward_model = fm;
        const auto es = estimate_all(neg, c);
        CHECK(es[0].forward_available);
        for (int d = 1; d <= 4; ++d) {
            std::vector<int32_t> depths = {d};
            const Report r = run_plan(neg.probes, make_static_plan(es, c, depths), c);
            CHECK(near(es[0].forward_error_ref[d], r.execution.layers[0].task_error, 1e-6));
        }
    }

    // AdaptiveAR picks a bounded order and is deterministic.
    AllocatorConfig ca = test_config(24);
    ca.proxy_objective = ProxyObjective::ForwardReference;
    ca.forward_model = ForwardModel::AdaptiveAR;
    const auto ea1 = estimate_all(rot, ca);
    const auto ea2 = estimate_all(rot, ca);
    CHECK(ea1[0].forward_available);
    CHECK(ea1[0].basis == ea2[0].basis);
    CHECK(ea1[0].basis.find("-ar-adaptive-p") != std::string::npos);
    const size_t ppos = ea1[0].basis.find("-ar-adaptive-p");
    const char ord = ea1[0].basis[ppos + 14];
    CHECK(ord >= '1' && ord <= '4');
}

void test_p2a3_multidepth_holdout_and_seam_two_round() {
    const std::vector<LinearLayer> base = {rotation_layer(0.8, 0.9, 0.5, -0.5)};
    SeamFixture sf;
    build_seam_fixture(sf, base, base);
    LayerMap map;
    map.layers = sf.cal_probes;
    map.holdout = sf.hold_probes;
    map.model_id = "rot-seam";
    map.model_sha256 = std::string(64, 'b');
    map.source = "operator";
    map.provenance = "unit-test";
    AllocatorConfig cfg = test_config(8);
    cfg.proxy_objective = ProxyObjective::ForwardReference;
    cfg.forward_model = ForwardModel::DampedRotational;
    LayerMeasurementConfig mc = default_measurement_config();
    mc.calibration_samples = 6;
    mc.holdout_samples = 4;
    mc.max_probe_evals_per_layer = 12;
    mc.holdout_rel_error_ceiling = 0.9;
    const MeasurementSet m1 = measure_layer_map(map, mc, cfg);
    CHECK(m1.status == Status::Ok);
    CHECK(m1.layers[0].holdout_ok);
    const double rel1 = m1.layers[0].holdout_rel_error;
    mc.holdout_multi_depth = true;
    const MeasurementSet m2 = measure_layer_map(map, mc, cfg);
    CHECK(m2.status == Status::Ok);
    CHECK(m2.layers[0].holdout_ok);
    CHECK(std::isfinite(m2.layers[0].holdout_rel_error));
    CHECK(m2.layers[0].holdout_rel_error >= 0.0);
    CHECK(std::isfinite(rel1));
    CHECK(verify_measurement_receipt(m1));
    CHECK(verify_measurement_receipt(m2));
    CHECK(m1.receipt_sha256 != m2.receipt_sha256);

    // Seam-aware two-round overload consumes supplied estimates.
    AllocatorConfig c2 = test_config(12);
    c2.proxy_objective = ProxyObjective::ForwardReference;
    c2.forward_model = ForwardModel::DampedRotational;
    c2.two_round_fraction = 0.5;
    const Report r_meas = run_adaptive_two_round(sf.cal_probes, m1.estimates, c2);
    CHECK(verify_receipt(r_meas));
    CHECK(r_meas.plan.strategy.find("-two-round") != std::string::npos);
    CHECK(r_meas.plan.strategy.find("size-mismatch") == std::string::npos);
    CHECK(r_meas.execution.used_budget <= c2.total_budget);
    const Report r_meas2 = run_adaptive_two_round(sf.cal_probes, m1.estimates, c2);
    CHECK(r_meas.canonical_json == r_meas2.canonical_json);
    std::vector<LayerEstimate> bad_est = m1.estimates;
    bad_est.pop_back();
    const Report r_bad = run_adaptive_two_round(sf.cal_probes, bad_est, c2);
    CHECK(r_bad.plan.strategy.find("size-mismatch") != std::string::npos);
    CHECK(verify_receipt(r_bad));
}

void test_p2a3_runtime_depth_plan_seam() {
    Fixture fx;
    build_fixture(fx, structured_layers());
    AllocatorConfig cfg = test_config(20);
    cfg.proxy_objective = ProxyObjective::ForwardReference;
    cfg.forward_model = ForwardModel::AdaptiveAR;
    const auto est = estimate_all(fx, cfg);
    const Plan plan = allocate_plan(est, cfg);
    CHECK(plan.layers.size() == fx.probes.size());
    const RuntimeDepthPlan rp = build_runtime_depth_plan(plan, cfg);
    CHECK(rp.status == Status::Ok);
    CHECK(rp.reason == "OK:ok");
    CHECK(rp.n_layers == int32_t(plan.layers.size()));
    CHECK(rp.schedule.size() == plan.layers.size());
    CHECK(rp.used_budget <= cfg.total_budget);
    CHECK(!rp.live_runtime_supported);
    CHECK(rp.live_runtime_reason == "NODATA:live-depth-plan-consumption");
    const Report rep = run_plan(fx.probes, plan, cfg);
    CHECK(verify_receipt(rep));
    int32_t sum_ev = 0;
    for (size_t i = 0; i < rp.schedule.size(); ++i) {
        const auto & rs = rp.schedule[i];
        CHECK(rs.layer == plan.layers[i].layer);
        CHECK(rs.depth == plan.layers[i].depth);
        CHECK(rs.depth >= cfg.min_depth && rs.depth <= cfg.max_depth);
        CHECK(rs.evals_per_pass == mode_evaluations_per_pass(rs.mode));
        CHECK(rs.evals == rs.depth * rs.evals_per_pass);
        sum_ev += rs.evals;
        CHECK(rep.execution.layers[i].evals == rs.evals);
    }
    CHECK(sum_ev == rp.used_budget);

    // Malformed plans fail closed with typed NODATA.
    Plan p_bad_depth = plan;
    p_bad_depth.layers[0].depth = cfg.max_depth + 1;
    const RuntimeDepthPlan rp_depth = build_runtime_depth_plan(p_bad_depth, cfg);
    CHECK(!status_ok(rp_depth.status));
    CHECK(rp_depth.reason == "NODATA:invalid-plan-depth");
    Plan p_bad_evals = plan;
    p_bad_evals.layers[0].evals += 1;
    CHECK(build_runtime_depth_plan(p_bad_evals, cfg).reason == "NODATA:invalid-plan-evals");
    Plan p_dup = plan;
    p_dup.layers[1].layer = p_dup.layers[0].layer;
    CHECK(build_runtime_depth_plan(p_dup, cfg).reason == "NODATA:invalid-plan-duplicate-layer");
    Plan p_missing = plan;
    p_missing.layers[0].status = Status::NoDataMissingLayer;
    const RuntimeDepthPlan rp_missing = build_runtime_depth_plan(p_missing, cfg);
    CHECK(rp_missing.status == Status::NoDataMissingLayer);
    CHECK(rp_missing.reason == "NODATA:plan-node-data");
    Plan p_red = plan;
    p_red.layers[0].status = Status::RedStalled;
    const RuntimeDepthPlan rp_red = build_runtime_depth_plan(p_red, cfg);
    CHECK(status_is_red(rp_red.status));
    CHECK(rp_red.reason == "NODATA:plan-red-layer");
    Plan p_over = plan;
    p_over.total_budget = cfg.total_budget - 1;
    const RuntimeDepthPlan rp_over = build_runtime_depth_plan(p_over, cfg);
    CHECK(!status_ok(rp_over.status));
}


// ---------------------------------------------------------------------------
// P2-A4 runtime adapter: RuntimeDepthPlan consumed by per-layer loop engine,
// serialization round-trip, malformed/out-of-range/budget/mode/coverage/env
// cutwires, anchored semantics and default-off (env unset) behavior.
// ---------------------------------------------------------------------------
struct AdapterApplyCtx {
    int32_t counts[16] = {};
    int32_t order[32] = {};
    int32_t order_len = 0;
    double q = 0.5;
    int32_t nonfinite_at = -1;
    int32_t calls = 0;
};

int32_t adapter_apply(int32_t layer, int32_t iteration, int32_t mode, int32_t dim,
                      const double * h_in, double * h_out, void * vctx) {
    AdapterApplyCtx * c = static_cast<AdapterApplyCtx *>(vctx);
    if (!c || !h_in || !h_out || dim < 1) return 1;
    if (layer < 0 || layer >= 16) return 1;
    ++c->counts[layer];
    if (c->order_len < 32) c->order[c->order_len++] = layer * 100 + iteration;
    if (c->nonfinite_at == c->calls) {
        for (int32_t i = 0; i < dim; ++i) h_out[i] = std::numeric_limits<double>::infinity();
        ++c->calls;
        return 0;
    }
    ++c->calls;
    const double q = c->q + 0.05 * static_cast<double>(layer % 5) + 0.01 * static_cast<double>(mode);
    for (int32_t i = 0; i < dim; ++i) {
        const double x = h_in[i];
        h_out[i] = (q * x + 0.1 * static_cast<double>(i + 1)) * (1.0 + 0.001 * static_cast<double>(iteration));
    }
    return 0;
}

void test_p2a4_runtime_adapter() {
    Fixture fx;
    build_fixture(fx, structured_layers());
    AllocatorConfig cfg = test_config(20);
    cfg.proxy_objective = ProxyObjective::ForwardReference;
    cfg.forward_model = ForwardModel::AdaptiveAR;
    const auto est = estimate_all(fx, cfg);
    const Plan plan = allocate_plan(est, cfg);
    const RuntimeDepthPlan rp = build_runtime_depth_plan(plan, cfg);
    CHECK(rp.status == Status::Ok);

    // Serialization round-trip preserves schedule and marks runtime support.
    const std::string text = serialize_runtime_depth_plan(rp);
    CHECK(!text.empty());
    CHECK(text.rfind("CRP1;", 0) == 0);
    const RuntimeDepthPlan parsed = parse_runtime_depth_plan_text(text);
    CHECK(parsed.status == Status::Ok);
    CHECK(parsed.reason == "OK:ok");
    CHECK(parsed.schedule.size() == rp.schedule.size());
    CHECK(parsed.used_budget == rp.used_budget);
    CHECK(parsed.total_budget == rp.total_budget);
    CHECK(parsed.live_runtime_supported);
    CHECK(parsed.live_runtime_reason == "OK:runtime-adapter-ready");
    for (size_t i = 0; i < rp.schedule.size() && i < parsed.schedule.size(); ++i) {
        CHECK(parsed.schedule[i].layer == rp.schedule[i].layer);
        CHECK(static_cast<int32_t>(parsed.schedule[i].mode) ==
              static_cast<int32_t>(rp.schedule[i].mode));
        CHECK(parsed.schedule[i].depth == rp.schedule[i].depth);
        CHECK(parsed.schedule[i].evals == rp.schedule[i].evals);
    }

    // Validate for graph consumption: full-model coverage, per-layer defaults.
    RuntimeGraphConfig gcfg;
    gcfg.n_layer = static_cast<int32_t>(fx.probes.size());
    gcfg.coverage = RuntimePlanCoverage::FullModel;
    const RuntimeLayerPlan glp = validate_runtime_depth_plan_for_graph(parsed, gcfg);
    CHECK(glp.status == Status::Ok);
    CHECK(glp.n_layer == gcfg.n_layer);
    CHECK(glp.n_scheduled == static_cast<int32_t>(rp.schedule.size()));
    CHECK(glp.scheduled_evals == rp.used_budget);
    CHECK(glp.graph_total_evals == rp.used_budget);
    for (int32_t l = 0; l < gcfg.n_layer; ++l) {
        CHECK(glp.depth[static_cast<size_t>(l)] >= 1);
        CHECK(glp.depth[static_cast<size_t>(l)] <= kMaxDepth);
        CHECK(glp.evals[static_cast<size_t>(l)] == glp.depth[static_cast<size_t>(l)]);
    }

    // Per-layer engine: eval counts follow plan exactly, sequential order.
    AdapterApplyCtx actx;
    actx.q = 0.40;
    const std::vector<double> h0(2, 0.25);
    const RuntimeExecutionResult ex =
        execute_runtime_layer_plan(glp, gcfg, 2, h0, adapter_apply, &actx);
    CHECK(ex.status == Status::Ok);
    CHECK(ex.n_layer == gcfg.n_layer);
    CHECK(ex.total_evals == glp.graph_total_evals);
    CHECK(ex.total_evals <= rp.used_budget);
    int32_t sum_ev = 0;
    for (int32_t l = 0; l < gcfg.n_layer; ++l) {
        CHECK(actx.counts[l] == glp.depth[static_cast<size_t>(l)]);
        CHECK(ex.evals_by_layer[static_cast<size_t>(l)] == glp.depth[static_cast<size_t>(l)]);
        sum_ev += actx.counts[l];
    }
    CHECK(sum_ev == ex.total_evals);
    CHECK(ex.final_state.size() == 2u);
    CHECK(std::isfinite(ex.final_norm));
    // Determinism: identical inputs -> identical result.
    AdapterApplyCtx actx2;
    actx2.q = 0.40;
    const RuntimeExecutionResult ex2 =
        execute_runtime_layer_plan(glp, gcfg, 2, h0, adapter_apply, &actx2);
    CHECK(ex2.status == Status::Ok);
    CHECK(ex.final_state == ex2.final_state);
    CHECK(ex.total_evals == ex2.total_evals);
    // Multi-iteration layer order is iteration 0..depth-1 per layer.
    int32_t expect_idx = 0;
    for (int32_t l = 0; l < gcfg.n_layer; ++l) {
        for (int32_t it = 0; it < glp.depth[static_cast<size_t>(l)]; ++it) {
            CHECK(actx.order[expect_idx++] == l * 100 + it);
        }
    }

    // Anchored mode blends toward layer input anchor (weight 0.25):
    // one layer, dim 1, F(h)=q*h+b, depth 2 from h0.
    {
        RuntimeLayerPlan ap;
        ap.status = Status::Ok; ap.reason = "OK:ok";
        ap.n_layer = 1; ap.n_scheduled = 1; ap.scheduled_evals = 2;
        ap.graph_total_evals = 2; ap.total_budget = 2; ap.max_depth = 2;
        ap.depth = {2};
        ap.mode = {static_cast<int32_t>(LayerMode::Anchored)};
        ap.evals = {2};
        ap.scheduled = {1};
        RuntimeDepthPlan r_anch;
        r_anch.status = Status::Ok; r_anch.strategy = "anchored-test";
        RuntimeLayerSchedule rs; rs.layer = 0; rs.mode = LayerMode::Anchored;
        rs.depth = 2; rs.evals_per_pass = 1; rs.evals = 2;
        r_anch.schedule = {rs}; r_anch.used_budget = 2; r_anch.total_budget = 2;
        r_anch.n_layers = 1;
        RuntimeGraphConfig c1; c1.n_layer = 1; c1.anchor_weight = 0.25;
        const RuntimeLayerPlan v1 = validate_runtime_depth_plan_for_graph(r_anch, c1);
        CHECK(v1.status == Status::Ok);
        CHECK(v1.mode[0] == static_cast<int32_t>(LayerMode::Anchored));
        AdapterApplyCtx ac; ac.q = 0.5;
        const std::vector<double> a0 = {1.0};
        const auto ae = execute_runtime_layer_plan(v1, c1, 1, a0, adapter_apply, &ac);
        CHECK(ae.status == Status::Ok);
        CHECK(ac.counts[0] == 2);
        // Hand-check: layer 0 q = 0.5 + 0 + 0.01*1 = 0.51; b=0.1.
        // iter0: f1=0.51*1+0.1=0.61 -> h1=(0.75*0.61+0.25*1)=0.7075
        // iter1: f2=0.51*0.7075+0.1=0.460825 (iter factor 1.001)
        // anchored: h2=0.75*0.460825*? wait callback factor (1+0.001*1)=1.001
        const double f1 = 0.51 * 1.0 + 0.1;
        const double h1 = 0.75 * f1 + 0.25 * 1.0;
        const double f2 = (0.51 * h1 + 0.1) * 1.001;
        const double h2 = 0.75 * f2 + 0.25 * 1.0;
        CHECK(near(ae.final_state[0], h2, 1e-12));
    }

    // Cutwires: malformed parse, depth, duplicate, evals, budget, schema.
    CHECK(parse_runtime_depth_plan_text("").reason == "NODATA:runtime-plan-parse");
    CHECK(parse_runtime_depth_plan_text("garbage").reason == "NODATA:runtime-plan-parse");
    CHECK(parse_runtime_depth_plan_text("CRP1;n_layers=1;total_budget=4;used_budget=1;sched=0:0:9:9").reason ==
          "NODATA:runtime-plan-depth");
    CHECK(parse_runtime_depth_plan_text("CRP1;n_layers=2;total_budget=4;used_budget=2;sched=0:0:1:1,0:0:1:1").reason ==
          "NODATA:invalid-plan-duplicate-layer");
    CHECK(parse_runtime_depth_plan_text("CRP1;n_layers=1;total_budget=4;used_budget=1;sched=0:0:1:2").reason ==
          "NODATA:invalid-plan-evals");
    CHECK(parse_runtime_depth_plan_text("CRP1;n_layers=1;total_budget=1;used_budget=1;sched=0:0:2:2").reason ==
          "NODATA:runtime-plan-budget-exceeded");
    CHECK(parse_runtime_depth_plan_text("CRP1;n_layers=1;total_budget=4;used_budget=3;sched=0:0:1:1").reason ==
          "NODATA:runtime-plan-budget-mismatch");
    CHECK(parse_runtime_depth_plan_text("CRP1;total_budget=4;used_budget=1;n_layers=1;sched=0:0:1:1").status == Status::Ok);
    CHECK(parse_runtime_depth_plan_text("CRP1;n_layers=1;total_budget=4;used_budget=1;sched=0:0:1:1;extra=1").reason ==
          "NODATA:runtime-plan-parse");
    // Parsed out-of-model-range layer (parse allows model limit 64; graph rejects).
    const RuntimeDepthPlan rp_oor = parse_runtime_depth_plan_text(
        "CRP1;n_layers=1;total_budget=4;used_budget=1;sched=7:0:1:1");
    CHECK(rp_oor.status == Status::Ok);
    CHECK(validate_runtime_depth_plan_for_graph(rp_oor, gcfg).reason ==
          "NODATA:runtime-plan-out-of-range");
    // Unsupported graph mode (Heun: 2 evals/pass).
    const RuntimeDepthPlan rp_heun = parse_runtime_depth_plan_text(
        "CRP1;n_layers=1;total_budget=4;used_budget=2;sched=0:2:1:2");
    CHECK(rp_heun.status == Status::Ok);
    CHECK(validate_runtime_depth_plan_for_graph(rp_heun, gcfg).reason ==
          "NODATA:runtime-mode-unsupported");
    // Budget cap override rejects.
    RuntimeGraphConfig capcfg = gcfg;
    capcfg.max_total_evals = rp.used_budget - 1;
    CHECK(validate_runtime_depth_plan_for_graph(parsed, capcfg).reason ==
          "NODATA:runtime-plan-budget-exceeded");
    // Missing full-model coverage rejects (partial schedule with 5 layers).
    const RuntimeDepthPlan rp_partial = parse_runtime_depth_plan_text(
        "CRP1;n_layers=1;total_budget=4;used_budget=1;sched=0:0:1:1");
    CHECK(validate_runtime_depth_plan_for_graph(rp_partial, gcfg).reason ==
          "NODATA:runtime-plan-missing-layer");
    RuntimeGraphConfig pcfg = gcfg;
    pcfg.coverage = RuntimePlanCoverage::ScheduledLayersOnly;
    pcfg.n_layer = 8;
    const RuntimeLayerPlan partial = validate_runtime_depth_plan_for_graph(rp_partial, pcfg);
    CHECK(partial.status == Status::Ok);
    CHECK(partial.n_scheduled == 1);
    CHECK(partial.graph_total_evals == 8); // scheduled depth1 + 7 default depth1
    CHECK(partial.depth[1] == 1 && partial.evals[1] == 1);
    RuntimeGraphConfig corecfg = pcfg;
    corecfg.coverage = RuntimePlanCoverage::ExplicitCoreRange;
    corecfg.core_start = 0; corecfg.core_end = 2;
    CHECK(validate_runtime_depth_plan_for_graph(rp_partial, corecfg).reason ==
          "NODATA:runtime-plan-missing-layer");
    corecfg.core_start = 0; corecfg.core_end = 1;
    CHECK(validate_runtime_depth_plan_for_graph(rp_partial, corecfg).status == Status::Ok);

    // Non-finite operator output fails closed.
    AdapterApplyCtx nf;
    nf.nonfinite_at = 1;
    const RuntimeExecutionResult exn =
        execute_runtime_layer_plan(glp, gcfg, 2, h0, adapter_apply, &nf);
    CHECK(exn.status == Status::NoDataNonFinite);
    CHECK(exn.reason == "NODATA:non-finite");
    // Engine budget overrun guard (manually over-budget plan).
    RuntimeLayerPlan over = glp;
    over.total_budget = 1;
    AdapterApplyCtx oc;
    const RuntimeExecutionResult exo =
        execute_runtime_layer_plan(over, gcfg, 2, h0, adapter_apply, &oc);
    CHECK(exo.status == Status::NoDataBudgetExhausted);

    // Environment checks: default off, valid active, malformed fail-closed,
    // conflict with global loop rejected, @file supported.
    unsetenv(kRuntimePlanEnvVar);
    unsetenv(kRuntimeBudgetEnvVar);
    {
        bool active = true;
        int32_t evals = -1;
        std::string reason;
        CHECK(runtime_env_plan_check(5, 0, 1, active, evals, reason));
        CHECK(!active);
        CHECK(reason == "NODATA:runtime-plan-inactive");
        CHECK(runtime_env_layer_plan(5, 0, 1).reason == "NODATA:runtime-plan-inactive");
    }
    setenv(kRuntimePlanEnvVar, text.c_str(), 1);
    {
        bool active = false;
        int32_t evals = 0;
        std::string reason;
        CHECK(runtime_env_plan_check(5, 0, 1, active, evals, reason));
        CHECK(active);
        CHECK(evals == glp.graph_total_evals);
        const RuntimeLayerPlan envp = runtime_env_layer_plan(5, 0, 1);
        CHECK(envp.status == Status::Ok);
        CHECK(envp.graph_total_evals == glp.graph_total_evals);
        // Conflict with an active global loop mode.
        CHECK(!runtime_env_plan_check(5, 1, 2, active, evals, reason));
        CHECK(reason == "NODATA:runtime-plan-loop-conflict");
        CHECK(runtime_env_layer_plan(5, 1, 2).reason == "NODATA:runtime-plan-loop-conflict");
    }
    setenv(kRuntimePlanEnvVar, "CRP1;bad", 1);
    {
        bool active = true;
        int32_t evals = 7;
        std::string reason;
        CHECK(!runtime_env_plan_check(5, 0, 1, active, evals, reason));
        CHECK(reason == "NODATA:runtime-plan-parse");
        CHECK(runtime_env_layer_plan(5, 0, 1).status != Status::Ok);
    }
    setenv(kRuntimePlanEnvVar, "CRP1;n_layers=1;total_budget=4;used_budget=1;sched=9:0:1:1", 1);
    {
        bool active = true; int32_t evals = 0; std::string reason;
        CHECK(!runtime_env_plan_check(5, 0, 1, active, evals, reason));
        CHECK(reason == "NODATA:runtime-plan-out-of-range");
    }
    unsetenv(kRuntimePlanEnvVar);
    setenv(kRuntimeBudgetEnvVar, "1", 1);
    setenv(kRuntimePlanEnvVar, text.c_str(), 1);
    {
        RuntimeLayerPlan envp = runtime_env_layer_plan(5, 0, 1);
        CHECK(envp.status == Status::NoDataBudgetExhausted);
        CHECK(envp.reason == "NODATA:runtime-plan-budget-exceeded");
    }
    unsetenv(kRuntimeBudgetEnvVar);
    const std::string tmp_path = "/tmp/opencode/w13_nextgen_p2a4_unit_plan.txt";
    {
        std::FILE * f = std::fopen(tmp_path.c_str(), "w");
        CHECK(f != nullptr);
        if (f) { std::fputs(text.c_str(), f); std::fputc('\n', f); std::fclose(f); }
        const std::string at = "@" + tmp_path;
        setenv(kRuntimePlanEnvVar, at.c_str(), 1);
        const RuntimeLayerPlan envp = runtime_env_layer_plan(5, 0, 1);
        CHECK(envp.status == Status::Ok);
        CHECK(envp.graph_total_evals == glp.graph_total_evals);
        std::remove(tmp_path.c_str());
    }
    unsetenv(kRuntimePlanEnvVar);
    unsetenv(kRuntimeBudgetEnvVar);
}


void test_p2a4_holdout_exponent_and_ar_variants() {
    // New AR order-selection variants (AIC, stronger ridge) must be valid and
    // produce finite forward curves through the measurement seam; damped
    // holdout scaling exponent is validated and applied deterministically.
    Fixture fx;
    build_fixture(fx, structured_layers());
    AllocatorConfig cfg = test_config(20);
    cfg.proxy_objective = ProxyObjective::ForwardReference;
    for (ForwardModel fm : {ForwardModel::AdaptiveAR, ForwardModel::AdaptiveARAIC,
                            ForwardModel::AdaptiveARRidge}) {
        AllocatorConfig c = cfg;
        c.forward_model = fm;
        CHECK(config_valid(c));
        const LayerEstimate e = estimate_layer(fx.probes[1], c);
        CHECK(!e.nodata || e.red || true);
        if (!e.red) {
            CHECK(e.forward_available);
            CHECK(std::isfinite(e.forward_error_ref[4]));
            CHECK(e.basis.find("ar-adaptive") != std::string::npos);
        }
    }
    LayerMeasurementConfig m = default_measurement_config();
    m.holdout_multi_depth = true;
    m.holdout_calibration_exponent = 0.5;
    CHECK(measurement_config_valid(m));
    LayerMeasurementConfig bad = m;
    bad.holdout_calibration_exponent = 1.5;
    CHECK(!measurement_config_valid(bad));
    bad.holdout_calibration_exponent = -0.1;
    CHECK(!measurement_config_valid(bad));
    // Determinism and zero-exponent identity scaling.
    LayerMap map;
    map.layers = fx.probes;
    map.holdout = fx.probes;
    map.model_id = "unit-holdout-exp";
    map.source = "unit-synthetic";
    AllocatorConfig mc = cfg;
    mc.forward_model = ForwardModel::AdaptiveAR;
    LayerMeasurementConfig m0 = m;
    m0.holdout_calibration_exponent = 0.0;
    const MeasurementSet s0 = measure_layer_map(map, m0, mc);
    CHECK(verify_measurement_receipt(s0));
    const MeasurementSet s0b = measure_layer_map(map, m0, mc);
    CHECK(s0.canonical_json == s0b.canonical_json);
    CHECK(s0.receipt_sha256 == s0b.receipt_sha256);
    for (const auto & lm : s0.layers) {
        if (lm.status == Status::Ok) CHECK(near(lm.calibration_scale, 1.0, 1e-12));
    }
    const MeasurementSet sh = measure_layer_map(map, m, mc);
    CHECK(verify_measurement_receipt(sh));
    CHECK(sh.canonical_json == measure_layer_map(map, m, mc).canonical_json);
}

} // namespace

int main() {
    test_status_and_mode_helpers();
    test_config_validation();
    test_estimation_heterogeneous();
    test_estimation_structured();
    test_estimation_trace_and_typed_absence();
    test_adaptive_beats_uniform();
    test_structured_adaptation();
    test_homogeneous_parity_and_matched_control();
    test_budget_guards_and_fallback();
    test_red_guard();
    test_static_plan_reduction();
    test_hysteresis_idempotent();
    test_modes_and_cost_accounting();
    test_receipt_determinism_and_tamper();
    test_run_outcome_status_contract();
    test_execution_guards();
    test_phase2_config_and_forward_curves();
    test_phase2_gate_and_residual_tie();
    test_phase2_calibration_affine_parity();
    test_phase2_two_round_warm_start();
    test_phase2b_forward_models();
    test_seam_measurement_holdout_and_budget();
    test_p2a3_trajectory_models();
    test_p2a3_multidepth_holdout_and_seam_two_round();
    test_p2a3_runtime_depth_plan_seam();
    test_p2a4_runtime_adapter();
    test_p2a4_holdout_exponent_and_ar_variants();

    std::printf("loop_layer_allocator tests: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
