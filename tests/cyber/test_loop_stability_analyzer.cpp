// Standalone C++17 unit test for cyber_llama::loop_stability (R320).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURES ONLY: every trace and operator below is a hand-written
// deterministic fixture (linear contraction, ill-conditioned diagonal,
// rotation, nonlinear map, divergent map, heterogeneous per-row map).
// Classical CPU arithmetic only: no quantum algorithm or speedup claim.
// A green test is not a live-model accuracy claim and this prototype has no
// production call path.

#include "cyber_llama/loop_stability_analyzer.hpp"
#include "cyber_llama/implicit_loop_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::loop_stability;
namespace il = cyber_llama::implicit_loop;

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

const double kPi = 3.14159265358979323846;

bool near(double a, double b, double eps) { return std::fabs(a - b) <= eps; }
bool finite_num(double v) { return std::isfinite(v); }

std::string flip_char(std::string s, size_t idx) {
    if (idx < s.size()) {
        s[idx] = (s[idx] == 'a') ? 'b' : 'a';
    }
    return s;
}

// ---------------------------------------------------------------------------
// Synthetic trace builders
// ---------------------------------------------------------------------------

struct TraceData {
    int32_t dim = 0;
    int32_t n_rows = 1;
    std::vector<double> h;
    std::vector<double> f;
    std::vector<int32_t> row_map;

    CalibrationInput input() const {
        CalibrationInput in;
        in.trace.dim = dim;
        in.trace.n_samples = static_cast<int32_t>(h.size() / static_cast<size_t>(dim));
        in.trace.h = h.data();
        in.trace.f = f.data();
        in.trace.row_of_element = row_map.empty() ? nullptr : row_map.data();
        in.trace.n_rows = row_map.empty() ? n_rows : n_rows;
        return in;
    }
};

TraceData trace_scalar_picard(double q, double star, double x0, int32_t n) {
    TraceData t;
    t.dim = 1;
    t.n_rows = 1;
    double x = x0;
    for (int32_t k = 0; k < n; ++k) {
        t.h.push_back(x);
        const double fx = q * x + (1.0 - q) * star;
        t.f.push_back(fx);
        x = fx;
    }
    return t;
}

TraceData trace_rotation_picard(double q, double theta, double x0, double y0, int32_t n) {
    TraceData t;
    t.dim = 2;
    t.n_rows = 1;
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    double x = x0;
    double y = y0;
    for (int32_t k = 0; k < n; ++k) {
        t.h.push_back(x);
        t.h.push_back(y);
        const double fx = q * (c * x - s * y);
        const double fy = q * (s * x + c * y);
        t.f.push_back(fx);
        t.f.push_back(fy);
        x = fx;
        y = fy;
    }
    return t;
}

TraceData trace_illcond_picard(int32_t n) {
    TraceData t;
    t.dim = 2;
    t.n_rows = 1;
    double x0 = 0.0, x1 = 0.0;
    for (int32_t k = 0; k < n; ++k) {
        t.h.push_back(x0);
        t.h.push_back(x1);
        const double y0 = 0.1 * x0 + 0.9 * 1.0;
        const double y1 = 0.99 * x1 + 0.01 * 1.0;
        t.f.push_back(y0);
        t.f.push_back(y1);
        x0 = y0;
        x1 = y1;
    }
    return t;
}

TraceData trace_hetero_rows_picard(int32_t n) {
    TraceData t;
    t.dim = 6;
    t.n_rows = 3;
    t.row_map = {0, 0, 1, 1, 2, 2};
    const double rates[3] = {0.2, 0.5, 0.8};
    const double stars[3] = {1.0, 2.0, 1.5};
    double x[6] = {0, 0, 0, 0, 0, 0};
    for (int32_t k = 0; k < n; ++k) {
        for (int32_t i = 0; i < 6; ++i) t.h.push_back(x[i]);
        for (int32_t i = 0; i < 6; ++i) {
            const int32_t row = i / 2;
            const double y = rates[row] * x[i] + (1.0 - rates[row]) * stars[row];
            t.f.push_back(y);
            x[i] = y;
        }
    }
    return t;
}

// ---------------------------------------------------------------------------
// Synthetic deterministic operators
// ---------------------------------------------------------------------------

struct LinCtx {
    int32_t dim = 0;
    std::vector<double> a; // row-major dim*dim
    std::vector<double> b; // dim
};

int32_t eval_lin(const double * h, double * out, int32_t dim, void * ctx) {
    const LinCtx * c = static_cast<const LinCtx *>(ctx);
    if (c == nullptr || h == nullptr || out == nullptr || dim != c->dim) return -1;
    for (int32_t i = 0; i < dim; ++i) {
        double s = c->b[static_cast<size_t>(i)];
        for (int32_t j = 0; j < dim; ++j) {
            s += c->a[static_cast<size_t>(i) * static_cast<size_t>(dim) +
                      static_cast<size_t>(j)] * h[j];
        }
        out[i] = s;
    }
    return 0;
}

int32_t eval_nonlinear_scalar(const double * h, double * out, int32_t dim, void *) {
    if (h == nullptr || out == nullptr || dim != 1) return -1;
    out[0] = 0.5 * h[0] + 0.3 * std::sin(h[0]) + 0.1;
    return 0;
}

int32_t eval_nonlinear_2d(const double * h, double * out, int32_t dim, void *) {
    if (h == nullptr || out == nullptr || dim != 2) return -1;
    out[0] = 0.4 * h[0] + 0.2 * std::sin(h[1]) + 0.1;
    out[1] = 0.4 * h[1] + 0.2 * std::cos(h[0]) - 0.05;
    return 0;
}

int32_t eval_nan_operator(const double *, double * out, int32_t dim, void *) {
    for (int32_t i = 0; i < dim; ++i) out[i] = std::numeric_limits<double>::quiet_NaN();
    return 0;
}

int32_t eval_error_operator(const double *, double *, int32_t, void *) { return -7; }

// ---------------------------------------------------------------------------
// Test-local looped-transformer runners (mirror looped_transformer / graph
// semantics without norm_match, which is called out as an unmodeled seam).
// ---------------------------------------------------------------------------

double pass_alpha_ref(double alpha_0, double gamma, int32_t pass_idx) {
    const double a0 = std::max(0.01, std::min(1.0, alpha_0));
    const int32_t exp = (pass_idx > 1) ? (pass_idx - 1) : 0;
    if (exp == 0) return a0;
    const double g = std::max(0.01, std::min(1.0, gamma));
    const double raw = a0 * std::pow(g, static_cast<double>(exp));
    return std::max(0.01, std::min(1.0, raw));
}

struct LoopRun {
    std::vector<double> h;
    double residual = std::numeric_limits<double>::quiet_NaN();
    int64_t evals = 0;
};

LoopRun run_looped_mode(RecommendedMode mode, int32_t n_loops, double alpha0,
                        double gamma, EvalFn fn, void * ctx, int32_t dim,
                        const std::vector<double> & h0, int64_t max_evals) {
    LoopRun out;
    out.h = h0;
    int64_t evals = 0;
    auto do_eval = [&](const std::vector<double> & in, std::vector<double> & tmp) -> bool {
        if (evals >= max_evals) return false;
        tmp.assign(static_cast<size_t>(dim), 0.0);
        if (fn(in.data(), tmp.data(), dim, ctx) != 0) return false;
        ++evals;
        return true;
    };
    auto rms = [&](const std::vector<double> & v) {
        double s = 0.0;
        for (double x : v) s += x * x;
        return std::sqrt(s / static_cast<double>(v.size()));
    };
    if (mode == RecommendedMode::Off || n_loops <= 1) {
        std::vector<double> f;
        if (do_eval(h0, f)) out.h = f;
    } else if (mode == RecommendedMode::AnchoredBanachCore) {
        std::vector<double> h = h0;
        for (int32_t p = 0; p < n_loops; ++p) {
            std::vector<double> h_in = h;
            if (p > 0) {
                const double a = pass_alpha_ref(alpha0, gamma, p);
                for (int32_t i = 0; i < dim; ++i) {
                    h_in[static_cast<size_t>(i)] =
                            (1.0 - a) * h0[static_cast<size_t>(i)] +
                            a * h[static_cast<size_t>(i)];
                }
            }
            std::vector<double> f;
            if (!do_eval(h_in, f)) break;
            h = f;
        }
        out.h = h;
    } else if (mode == RecommendedMode::HeunRk2Midpoint) {
        std::vector<double> h = h0;
        for (int32_t p = 0; p < n_loops; ++p) {
            const double a = pass_alpha_ref(alpha0, gamma, p + 1);
            std::vector<double> f1;
            if (!do_eval(h, f1)) break;
            std::vector<double> hmid(static_cast<size_t>(dim), 0.0);
            for (int32_t i = 0; i < dim; ++i) {
                hmid[static_cast<size_t>(i)] =
                        h[static_cast<size_t>(i)] +
                        0.5 * a * (f1[static_cast<size_t>(i)] - h[static_cast<size_t>(i)]);
            }
            std::vector<double> f2;
            if (!do_eval(hmid, f2)) break;
            for (int32_t i = 0; i < dim; ++i) {
                h[static_cast<size_t>(i)] +=
                        a * (f2[static_cast<size_t>(i)] - hmid[static_cast<size_t>(i)]);
            }
        }
        out.h = h;
    } else if (mode == RecommendedMode::AcceleratedFixedPoint) {
        const double mu = std::max(0.0, std::min(0.9, gamma));
        std::vector<double> h = h0;
        std::vector<double> v(static_cast<size_t>(dim), 0.0);
        for (int32_t p = 0; p < n_loops; ++p) {
            const double a = pass_alpha_ref(alpha0, gamma, p + 1);
            std::vector<double> f;
            if (!do_eval(h, f)) break;
            double hsq = 0.0, fsq = 0.0, vsq = 0.0;
            for (int32_t i = 0; i < dim; ++i) {
                v[static_cast<size_t>(i)] =
                        mu * v[static_cast<size_t>(i)] +
                        a * (f[static_cast<size_t>(i)] - h[static_cast<size_t>(i)]);
                hsq += h[static_cast<size_t>(i)] * h[static_cast<size_t>(i)];
                fsq += f[static_cast<size_t>(i)] * f[static_cast<size_t>(i)];
                vsq += v[static_cast<size_t>(i)] * v[static_cast<size_t>(i)];
            }
            const double ref = std::sqrt(hsq / dim + 1e-6) +
                               std::sqrt(fsq / dim + 1e-6);
            const double vrms = std::sqrt(vsq / dim + 1e-6);
            double scale = 1.0;
            if (vrms > 0.0) scale = std::max(0.0, std::min(1.0, 2.0 * ref / vrms));
            for (int32_t i = 0; i < dim; ++i) {
                h[static_cast<size_t>(i)] += scale * v[static_cast<size_t>(i)];
                v[static_cast<size_t>(i)] *= scale;
            }
        }
        out.h = h;
    } else if (mode == RecommendedMode::Rk4Residual) {
        std::vector<double> h = h0;
        for (int32_t p = 0; p < n_loops; ++p) {
            const double a = pass_alpha_ref(alpha0, gamma, p + 1);
            std::vector<double> f1;
            if (!do_eval(h, f1)) break;
            std::vector<double> k1(static_cast<size_t>(dim), 0.0);
            std::vector<double> h2(static_cast<size_t>(dim), 0.0);
            for (int32_t i = 0; i < dim; ++i) {
                k1[static_cast<size_t>(i)] = f1[static_cast<size_t>(i)] - h[static_cast<size_t>(i)];
                h2[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] + 0.5 * a * k1[static_cast<size_t>(i)];
            }
            std::vector<double> f2;
            if (!do_eval(h2, f2)) break;
            std::vector<double> k2(static_cast<size_t>(dim), 0.0);
            std::vector<double> h3(static_cast<size_t>(dim), 0.0);
            for (int32_t i = 0; i < dim; ++i) {
                k2[static_cast<size_t>(i)] = f2[static_cast<size_t>(i)] - h2[static_cast<size_t>(i)];
                h3[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] + 0.5 * a * k2[static_cast<size_t>(i)];
            }
            std::vector<double> f3;
            if (!do_eval(h3, f3)) break;
            std::vector<double> k3(static_cast<size_t>(dim), 0.0);
            std::vector<double> h4(static_cast<size_t>(dim), 0.0);
            for (int32_t i = 0; i < dim; ++i) {
                k3[static_cast<size_t>(i)] = f3[static_cast<size_t>(i)] - h3[static_cast<size_t>(i)];
                h4[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] + a * k3[static_cast<size_t>(i)];
            }
            std::vector<double> f4;
            if (!do_eval(h4, f4)) break;
            for (int32_t i = 0; i < dim; ++i) {
                const double k4 = f4[static_cast<size_t>(i)] - h4[static_cast<size_t>(i)];
                h[static_cast<size_t>(i)] +=
                        (a / 6.0) * (k1[static_cast<size_t>(i)] + 2.0 * k2[static_cast<size_t>(i)] +
                                     2.0 * k3[static_cast<size_t>(i)] + k4);
            }
        }
        out.h = h;
    } else {
        out.h = h0;
    }
    std::vector<double> f_final;
    if (do_eval(out.h, f_final)) {
        std::vector<double> r(static_cast<size_t>(dim), 0.0);
        for (int32_t i = 0; i < dim; ++i) {
            r[static_cast<size_t>(i)] =
                    f_final[static_cast<size_t>(i)] - out.h[static_cast<size_t>(i)];
        }
        out.residual = rms(r);
    }
    out.evals = evals;
    return out;
}

LoopRun run_implicit_control(il::Mode mode, int32_t max_iters, double damping,
                             int32_t memory, double momentum, EvalFn fn, void * ctx,
                             int32_t dim, const std::vector<double> & h0) {
    il::Problem p;
    p.dim = dim;
    p.eval = fn;
    p.ctx = ctx;
    il::Config c = il::default_config(mode);
    c.max_iters = max_iters;
    c.tol = 1e-30;
    c.rtol = 1e-12;
    c.atol = 1e-15;
    c.damping = damping;
    c.anderson_memory = memory;
    c.momentum = momentum;
    const il::Result r = il::solve_vector(p, h0.data(), c);
    LoopRun out;
    out.h = r.h;
    out.residual = r.stats.final_residual;
    out.evals = r.stats.evaluations;
    return out;
}

LoopRun run_recommendation(const Recommendation & rec, EvalFn fn, void * ctx,
                           int32_t dim, const std::vector<double> & h0,
                           int64_t max_evals) {
    if (rec.mode == RecommendedMode::Anderson) {
        return run_implicit_control(il::Mode::Anderson, rec.params.n_loops,
                                    rec.params.damping, rec.params.anderson_memory,
                                    0.0, fn, ctx, dim, h0);
    }
    return run_looped_mode(rec.mode, rec.params.n_loops, rec.params.alpha0,
                           rec.params.gamma, fn, ctx, dim, h0, max_evals);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_meta_and_sha() {
    std::printf("[SECTION] meta / SHA-256 / config validation\n");
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(claim()).find("no quantum") != std::string::npos);
    CHECK(std::string(scope_note()).find("SYNTHETIC") != std::string::npos);
    CHECK(std::string(scope_note()).find("no live-model") != std::string::npos);
    CHECK(std::string(status_reason(Status::Ok)) == "OK:analyzed");
    CHECK(std::string(status_reason(Status::NoDataTooFewIterations)) ==
          "NODATA:too-few-iterations");
    CHECK(std::string(status_reason(Status::NoDataNonFinite)) == "NODATA:non-finite");
    CHECK(std::string(status_reason(Status::NoDataDegenerate)) ==
          "NODATA:degenerate-trace");
    CHECK(std::string(status_reason(Status::NoDataInvalidConfig)) ==
          "NODATA:invalid-config");
    CHECK(std::string(status_reason(Status::NoDataEmpty)) == "NODATA:empty-trace");
    CHECK(std::string(status_reason(Status::NoDataOperatorError)) ==
          "NODATA:operator-error");
    CHECK(std::string(status_reason(Status::NoDataBudgetExhausted)) ==
          "NODATA:budget-exhausted");
    CHECK(std::string(status_reason(Status::RedDivergence)) ==
          "RED:divergence-detected");
    CHECK(status_ok(Status::Ok));
    CHECK(!status_ok(Status::RedDivergence));
    CHECK(status_is_nodata(Status::NoDataTooFewIterations));
    CHECK(!status_is_nodata(Status::RedDivergence));
    CHECK(status_is_red(Status::RedDivergence));
    CHECK(std::string(mode_name(RecommendedMode::Off)) == "off");
    CHECK(std::string(mode_name(RecommendedMode::AnchoredBanachCore)) ==
          "anchored-banach-core");
    CHECK(std::string(mode_name(RecommendedMode::HeunRk2Midpoint)) ==
          "heun-rk2-midpoint");
    CHECK(std::string(mode_name(RecommendedMode::AcceleratedFixedPoint)) ==
          "accelerated-fixed-point");
    CHECK(std::string(mode_name(RecommendedMode::Anderson)) == "anderson");
    CHECK(std::string(mode_name(RecommendedMode::Rk4Residual)) == "rk4-residual");
    CHECK(std::string(schedule_name(Schedule::Constant)) == "constant");
    CHECK(std::string(schedule_name(Schedule::GeometricDecay)) == "geometric-decay");

    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("abc")) != sha256_hex(std::string("abd")));

    AnalyzerConfig ac = default_analyzer_config();
    CHECK(ac.evidence_label == "SYNTHETIC");
    CHECK(analyzer_config_valid(ac));
    CHECK(std::string(analyzer_config_reason(ac)) == "OK");
    RecommendConfig rc = default_recommend_config();
    CHECK(recommend_config_valid(rc));
    CHECK(std::string(recommend_config_reason(rc)) == "OK");

    // Exhaustive field guards on both config structs.
    {
        AnalyzerConfig bad = ac;
        bad.min_steps = 1;
        CHECK(!analyzer_config_valid(bad));
        CHECK(std::string(analyzer_config_reason(bad)).rfind("NODATA:", 0) == 0);
        bad = ac;
        bad.max_steps = 3;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.min_rate_steps = 1;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.eval_budget = 0;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.max_probe_directions = -1;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.probe_epsilon = 0.0;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.divergence_limit = 0.5;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.divergence_growth = 1.0;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.oscillatory_cosine = 2.0;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.target_tol = 0.0;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.degenerate_tol = 0.0;
        CHECK(!analyzer_config_valid(bad));
        bad = ac;
        bad.evidence_label.clear();
        CHECK(!analyzer_config_valid(bad));
    }
    {
        RecommendConfig bad = rc;
        bad.eval_budget = 0;
        CHECK(!recommend_config_valid(bad));
        CHECK(std::string(recommend_config_reason(bad)).rfind("NODATA:", 0) == 0);
        bad = rc;
        bad.min_loops = 0;
        CHECK(!recommend_config_valid(bad));
        bad = rc;
        bad.max_loops = 9;
        CHECK(!recommend_config_valid(bad));
        bad = rc;
        bad.target_tol = 0.0;
        CHECK(!recommend_config_valid(bad));
    }
}

void test_contraction_slow_fast() {
    std::printf("[SECTION] slow/fast contractive traces\n");
    AnalyzerConfig ac = default_analyzer_config();
    ac.target_tol = 1e-6;
    ac.max_steps = 256;

    // Slow contraction q=0.9, star=1, h0=0 => initial residual 0.1.
    {
        TraceData t = trace_scalar_picard(0.9, 1.0, 0.0, 180);
        const CalibrationInput in = t.input();
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::Ok);
        CHECK(a.reason == "OK:analyzed");
        CHECK(a.samples_used == 180);
        CHECK(a.method == "trace");
        CHECK(near(a.contraction_estimate, 0.9, 1e-9));
        CHECK(near(a.residual_decay_rate, 0.9, 1e-7));
        CHECK(near(a.spectral_radius_estimate, 0.9, 1e-9));
        CHECK(near(a.lipschitz_proxy, 0.9, 1e-6));
        CHECK(near(a.conditioning_proxy, 1.0, 1e-9));
        CHECK(a.conditioning_basis == "trace-spectral-gap-dispersion");
        CHECK(!a.oscillatory);
        CHECK(!a.diverging);
        CHECK(a.picard_consistent);
        CHECK(a.rows.size() == 1u);
        CHECK(a.steps_to_target >= 100 && a.steps_to_target <= 120);
        CHECK(a.final_residual <= ac.target_tol);

        RecommendConfig rc = default_recommend_config();
        rc.eval_budget = 16;
        rc.target_tol = 1e-6;
        RecommendConfig rc_graph = rc;
        rc_graph.allow_graph_change = true;
        Report rep = analyze_and_recommend(in, ac, rc);
        CHECK(rep.analysis.status == Status::Ok);
        CHECK(rep.recommendation.status == Status::Ok);
        CHECK(rep.recommendation.mode != RecommendedMode::Off);
        CHECK(rep.recommendation.safe);
        CHECK(rep.recommendation.estimated_evaluation_cost <= rc.eval_budget);
        CHECK(finite_num(rep.recommendation.predicted_final_residual));
        CHECK(verify_receipt(rep));
        Report rep_graph = analyze_and_recommend(in, ac, rc_graph);
        CHECK(rep_graph.recommendation.status == Status::Ok);
        CHECK(verify_receipt(rep_graph));
    }

    // Fast contraction q=0.2, star=1, h0=0 => initial residual 0.8.
    {
        TraceData t = trace_scalar_picard(0.2, 1.0, 0.0, 16);
        const CalibrationInput in = t.input();
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::Ok);
        CHECK(near(a.contraction_estimate, 0.2, 1e-9));
        CHECK(near(a.residual_decay_rate, 0.2, 1e-6));
        CHECK(near(a.spectral_radius_estimate, 0.2, 1e-9));
        CHECK(near(a.lipschitz_proxy, 0.2, 1e-7));
        CHECK(a.steps_to_target == 9);
        CHECK(a.final_residual <= ac.target_tol);
        CHECK(a.rows.size() == 1u && a.rows[0].converged);
        CHECK(a.rows[0].steps_to_target == 9);

        RecommendConfig rc = default_recommend_config();
        rc.eval_budget = 8;
        rc.target_tol = 1e-6;
        Report rep = analyze_and_recommend(in, ac, rc);
        CHECK(rep.recommendation.status == Status::Ok);
        CHECK(rep.recommendation.mode != RecommendedMode::Off);
        CHECK(rep.recommendation.reaches_target);
        CHECK(rep.recommendation.estimated_evaluation_cost <= rc.eval_budget);
        CHECK(rep.recommendation.predicted_final_residual <= rc.target_tol);
        CHECK(rep.recommendation.prediction_basis == "linear-eigen-model");
        CHECK(verify_receipt(rep));
    }

    // If even one traversal already meets the target, recommend OFF (cheapest).
    {
        TraceData t = trace_scalar_picard(0.5, 1.0, 0.0, 8);
        AnalyzerConfig conv = default_analyzer_config();
        conv.target_tol = 0.6;
        RecommendConfig rc_off = default_recommend_config();
        rc_off.eval_budget = 8;
        rc_off.target_tol = 0.6;
        Report rep = analyze_and_recommend(t.input(), conv, rc_off);
        CHECK(rep.analysis.status == Status::Ok);
        CHECK(rep.recommendation.status == Status::Ok);
        CHECK(rep.recommendation.mode == RecommendedMode::Off);
        CHECK(rep.recommendation.reaches_target);
        CHECK(rep.recommendation.safe);
        CHECK(rep.recommendation.estimated_evaluation_cost == 1);
        CHECK(rep.recommendation.params.n_loops == 1);
        CHECK(rep.recommendation.params.core_evaluations_per_step == 0);
        CHECK(verify_receipt(rep));
    }

    // Trace longer than max_steps is bounded (first max_steps consumed).
    {
        TraceData t = trace_scalar_picard(0.5, 1.0, 0.0, 300);
        AnalyzerConfig bounded = ac;
        bounded.max_steps = 8;
        StabilityAnalysis a = analyze(t.input(), bounded);
        CHECK(a.status == Status::Ok);
        CHECK(a.samples_input == 300);
        CHECK(a.samples_used == 8);
        CHECK(near(a.contraction_estimate, 0.5, 1e-9));
    }
}

void test_ill_conditioned() {
    std::printf("[SECTION] ill-conditioned trace + dense Jacobian probe\n");
    AnalyzerConfig ac = default_analyzer_config();
    TraceData t = trace_illcond_picard(24);
    const CalibrationInput in = t.input();
    StabilityAnalysis a = analyze(in, ac);
    CHECK(a.status == Status::Ok);
    CHECK(near(a.contraction_estimate, 0.99, 1e-9));
    CHECK(near(a.spectral_radius_estimate, 0.99, 1e-9));
    CHECK(a.residual_decay_rate < 0.9); // transient mixes 0.1 and 0.99
    CHECK(a.residual_decay_rate > 0.7);
    CHECK(finite_num(a.conditioning_proxy));
    CHECK(near(a.conditioning_proxy, 90.0, 0.05));
    CHECK(a.conditioning_basis == "trace-spectral-gap-dispersion");
    CHECK(!a.oscillatory);
    CHECK(a.picard_consistent);
    CHECK(a.rows.size() == 1u);
    CHECK(near(a.rows[0].contraction_estimate, 0.99, 1e-9));

    // Callable operator path: deterministic Picard generation + dense Jacobian.
    LinCtx ctx;
    ctx.dim = 2;
    ctx.a = {0.1, 0.0, 0.0, 0.99};
    ctx.b = {0.9, 0.01};
    std::vector<double> h0 = {0.0, 0.0};
    CalibrationInput op_in;
    op_in.problem.dim = 2;
    op_in.problem.eval = eval_lin;
    op_in.problem.ctx = &ctx;
    op_in.h0 = h0.data();
    op_in.h0_len = 2;
    AnalyzerConfig op_cfg = default_analyzer_config();
    op_cfg.eval_budget = 64;
    op_cfg.max_steps = 64;
    StabilityAnalysis op_a = analyze(op_in, op_cfg);
    CHECK(op_a.status == Status::Ok);
    CHECK(op_a.method == "operator-picard+probe");
    CHECK(op_a.probe_evaluations == 2);
    CHECK(op_a.evaluations_used <= 64);
    CHECK(op_a.spectral_basis == "dense-jacobian-power");
    CHECK(near(op_a.spectral_radius_estimate, 0.99, 1e-5));
    CHECK(op_a.conditioning_basis == "jacobian-i-minus-j-svd");
    CHECK(near(op_a.conditioning_proxy, 90.0, 0.5));
    CHECK(near(op_a.lipschitz_proxy, 0.99, 1e-4));

    // Trace + callable operator uses probes at the last trace state.
    CalibrationInput both = in;
    both.problem = op_in.problem;
    both.h0 = h0.data();
    both.h0_len = 2;
    AnalyzerConfig both_cfg = default_analyzer_config();
    both_cfg.eval_budget = 8;
    StabilityAnalysis both_a = analyze(both, both_cfg);
    CHECK(both_a.status == Status::Ok);
    CHECK(both_a.method == "trace+probe");
    CHECK(both_a.probe_evaluations == 2);
    CHECK(both_a.evaluations_used == 2);
    CHECK(both_a.spectral_basis == "dense-jacobian-power");

    // Recommender: future Anderson mode only when graph change allowed.
    RecommendConfig rc = default_recommend_config();
    rc.eval_budget = 16;
    rc.allow_graph_change = false;
    Report rep_no = analyze_and_recommend(in, ac, rc);
    CHECK(rep_no.recommendation.status == Status::Ok);
    CHECK(rep_no.recommendation.mode != RecommendedMode::Anderson);
    CHECK(!rep_no.recommendation.requires_graph_change);
    CHECK(rep_no.recommendation.safe);
    RecommendConfig rc_graph = rc;
    rc_graph.allow_graph_change = true;
    Report rep_graph = analyze_and_recommend(in, ac, rc_graph);
    CHECK(rep_graph.recommendation.status == Status::Ok);
    CHECK(rep_graph.recommendation.mode == RecommendedMode::Anderson);
    CHECK(rep_graph.recommendation.requires_graph_change);
    CHECK(rep_graph.recommendation.looped_transformer_mode == -1);
    CHECK(rep_graph.recommendation.params.anderson_memory >= 2);
    CHECK(rep_graph.recommendation.params.anderson_memory <= 8);
    CHECK(rep_graph.recommendation.reaches_target);
    CHECK(rep_graph.recommendation.predicted_final_residual <= rc_graph.target_tol);
    CHECK(verify_receipt(rep_graph));
}

void test_oscillatory_rotation() {
    std::printf("[SECTION] oscillatory rotation traces\n");
    AnalyzerConfig ac = default_analyzer_config();
    const double theta = 2.0 * kPi / 3.0;
    TraceData t = trace_rotation_picard(0.8, theta, 1.0, 0.0, 16);
    const CalibrationInput in = t.input();
    StabilityAnalysis a = analyze(in, ac);
    CHECK(a.status == Status::Ok);
    CHECK(a.oscillatory);
    CHECK(near(a.oscillation_score, std::cos(theta), 1e-9));
    CHECK(near(a.contraction_estimate, 0.8, 1e-9));
    CHECK(near(a.residual_decay_rate, 0.8, 1e-9));
    CHECK(near(a.spectral_radius_estimate, 0.8, 1e-9));
    CHECK(near(a.lipschitz_proxy, 0.8, 1e-9));
    CHECK(!a.diverging);
    CHECK(a.picard_consistent);

    // 90-degree rotation has near-zero residual alignment and is still flagged.
    TraceData t90 = trace_rotation_picard(0.9, kPi / 2.0, 1.0, 0.0, 16);
    const CalibrationInput in90 = t90.input();
    StabilityAnalysis a90 = analyze(in90, ac);
    CHECK(a90.status == Status::Ok);
    CHECK(a90.oscillatory);
    CHECK(std::fabs(a90.oscillation_score) < 0.05);
    CHECK(near(a90.contraction_estimate, 0.9, 1e-9));

    RecommendConfig rc = default_recommend_config();
    rc.eval_budget = 16;
    rc.allow_graph_change = false;
    Report rep = analyze_and_recommend(in, ac, rc);
    CHECK(rep.recommendation.status == Status::Ok);
    CHECK(rep.recommendation.safe);
    CHECK(rep.recommendation.mode != RecommendedMode::Off);
    CHECK(rep.recommendation.mode != RecommendedMode::Anderson);
    CHECK(rep.recommendation.looped_transformer_mode >= 1);
    CHECK(rep.recommendation.looped_transformer_mode <= 4);
    CHECK(rep.recommendation.estimated_evaluation_cost <= rc.eval_budget);
    CHECK(finite_num(rep.recommendation.predicted_final_residual));
    CHECK(verify_receipt(rep));

    RecommendConfig rc_graph = rc;
    rc_graph.allow_graph_change = true;
    Report rep_graph = analyze_and_recommend(in, ac, rc_graph);
    CHECK(rep_graph.recommendation.status == Status::Ok);
    CHECK(rep_graph.recommendation.mode == RecommendedMode::Anderson);
}

void test_nonlinear() {
    std::printf("[SECTION] nonlinear synthetic operator\n");
    AnalyzerConfig ac = default_analyzer_config();
    TraceData t;
    t.dim = 1;
    t.n_rows = 1;
    double x = 1.0;
    for (int32_t k = 0; k < 32; ++k) {
        t.h.push_back(x);
        const double y = 0.5 * x + 0.3 * std::sin(x) + 0.1;
        t.f.push_back(y);
        x = y;
    }
    const CalibrationInput in = t.input();
    StabilityAnalysis a = analyze(in, ac);
    CHECK(a.status == Status::Ok);
    CHECK(a.picard_consistent);
    CHECK(!a.diverging);
    CHECK(!a.oscillatory);
    CHECK(finite_num(a.contraction_estimate));
    CHECK(a.contraction_estimate > 0.5 && a.contraction_estimate < 0.9);
    CHECK(finite_num(a.residual_decay_rate));
    CHECK(finite_num(a.lipschitz_proxy));
    CHECK(a.lipschitz_proxy > 0.5);
    CHECK(finite_num(a.conditioning_proxy));
    CHECK(near(a.conditioning_proxy, 1.0, 1e-9));

    RecommendConfig rc = default_recommend_config();
    rc.eval_budget = 16;
    Report rep = analyze_and_recommend(in, ac, rc);
    CHECK(rep.recommendation.status == Status::Ok);
    CHECK(rep.recommendation.mode != RecommendedMode::Off);
    CHECK(rep.recommendation.safe);
    CHECK(rep.recommendation.estimated_evaluation_cost <= rc.eval_budget);
    CHECK(verify_receipt(rep));

    // Coupled 2D callable nonlinear operator with dense Jacobian probe.
    CalibrationInput op_in;
    op_in.problem.dim = 2;
    op_in.problem.eval = eval_nonlinear_2d;
    op_in.problem.ctx = nullptr;
    std::vector<double> h0 = {0.0, 0.0};
    op_in.h0 = h0.data();
    op_in.h0_len = 2;
    AnalyzerConfig op_cfg = default_analyzer_config();
    op_cfg.eval_budget = 32;
    op_cfg.max_steps = 24;
    StabilityAnalysis op_a = analyze(op_in, op_cfg);
    CHECK(op_a.status == Status::Ok);
    CHECK(op_a.method == "operator-picard+probe");
    CHECK(op_a.probe_evaluations == 2);
    CHECK(op_a.evaluations_used <= 32);
    CHECK(op_a.spectral_basis == "dense-jacobian-power");
    CHECK(op_a.conditioning_basis == "jacobian-i-minus-j-svd");
    CHECK(finite_num(op_a.spectral_radius_estimate));
    CHECK(finite_num(op_a.conditioning_proxy));
    CHECK(op_a.conditioning_proxy >= 1.0);
    CHECK(finite_num(op_a.lipschitz_proxy));
    CHECK(!op_a.diverging);
}

void test_heterogeneous_rows() {
    std::printf("[SECTION] heterogeneous per-row convergence\n");
    AnalyzerConfig ac = default_analyzer_config();
    ac.target_tol = 0.1;
    TraceData t = trace_hetero_rows_picard(12);
    const CalibrationInput in = t.input();
    StabilityAnalysis a = analyze(in, ac);
    CHECK(a.status == Status::Ok);
    CHECK(a.n_rows == 3);
    CHECK(a.rows.size() == 3u);
    const double rates[3] = {0.2, 0.5, 0.8};
    for (int32_t r = 0; r < 3; ++r) {
        const RowAnalysis & row = a.rows[static_cast<size_t>(r)];
        CHECK(row.row == r);
        CHECK(row.elements == 2);
        CHECK(near(row.contraction_estimate, rates[r], 1e-9));
        CHECK(near(row.residual_decay_rate, rates[r], 1e-6));
        CHECK(row.converged);
        CHECK(!row.oscillatory);
        CHECK(!row.diverging);
        CHECK(row.status == Status::Ok);
    }
    CHECK(a.rows[0].steps_to_target == 2);
    CHECK(a.rows[1].steps_to_target == 4);
    CHECK(a.rows[2].steps_to_target == 5);
    CHECK(a.rows[0].steps_to_target < a.rows[1].steps_to_target);
    CHECK(a.rows[1].steps_to_target < a.rows[2].steps_to_target);
    CHECK(near(a.conditioning_proxy, 4.0, 1e-4));
    CHECK(a.conditioning_basis == "trace-spectral-gap-dispersion");

    RecommendConfig rc = default_recommend_config();
    rc.eval_budget = 8;
    rc.max_loops = 8;
    rc.target_tol = 0.1;
    Report rep = analyze_and_recommend(in, ac, rc);
    CHECK(rep.recommendation.status == Status::Ok);
    CHECK(rep.recommendation.reaches_target);
    CHECK(rep.recommendation.params.per_row_early_exit);
    CHECK(rep.recommendation.row_loops.size() == 3u);
    CHECK(rep.recommendation.row_loops[0].reaches_target);
    CHECK(rep.recommendation.row_loops[1].reaches_target);
    CHECK(rep.recommendation.row_loops[2].reaches_target);
    CHECK(rep.recommendation.row_loops[0].loops_to_target <=
          rep.recommendation.row_loops[1].loops_to_target);
    CHECK(rep.recommendation.row_loops[1].loops_to_target <=
          rep.recommendation.row_loops[2].loops_to_target);
    CHECK(rep.recommendation.row_loops[0].loops_to_target <
          rep.recommendation.row_loops[2].loops_to_target);
    CHECK(rep.recommendation.params.early_exit_residual_tol == rc.target_tol);
    CHECK(verify_receipt(rep));
}

void test_divergence_and_typed_errors() {
    std::printf("[SECTION] divergence / nonfinite / degenerate / insufficient typed statuses\n");
    AnalyzerConfig ac = default_analyzer_config();
    RecommendConfig rc = default_recommend_config();
    rc.eval_budget = 16;

    // Divergent linear trace F(h) = 2h + 1.
    {
        TraceData t = trace_scalar_picard(2.0, -1.0, 0.0, 12);
        const CalibrationInput in = t.input();
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::RedDivergence);
        CHECK(a.reason == "RED:divergence-detected");
        CHECK(a.diverging);
        CHECK(std::isnan(a.final_residual) ? false : a.final_residual > a.initial_residual);
        CHECK(near(a.contraction_estimate, 2.0, 1e-9));
        CHECK(!a.oscillatory);
        Recommendation rec = recommend(a, rc);
        CHECK(rec.status == Status::RedDivergence);
        CHECK(rec.reason == "RED:divergence-not-recommended");
        CHECK(rec.mode == RecommendedMode::Off);
        CHECK(!rec.safe);
        CHECK(rec.estimated_evaluation_cost == 1);
        Report rep = seal_report(a, rec);
        CHECK(verify_receipt(rep));
        CHECK(rep.canonical_json.find("\"diverging\":true") != std::string::npos);
    }

    // Non-finite trace (NaN) is typed NODATA, never a pass.
    {
        TraceData t = trace_scalar_picard(0.5, 1.0, 0.0, 8);
        t.f[3] = std::numeric_limits<double>::quiet_NaN();
        const CalibrationInput in = t.input();
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::NoDataNonFinite);
        CHECK(a.reason == "NODATA:non-finite");
        CHECK(a.nonfinite);
        CHECK(std::isnan(a.final_residual));
        CHECK(std::isnan(a.contraction_estimate));
        Recommendation rec = recommend(a, rc);
        CHECK(rec.status == Status::NoDataNonFinite);
        CHECK(rec.mode == RecommendedMode::Off);
        CHECK(!rec.safe);
        Report rep = seal_report(a, rec);
        CHECK(verify_receipt(rep));
        CHECK(rep.canonical_json.find("\"initial_residual\":null") != std::string::npos);
        CHECK(rep.canonical_json.find("\"nonfinite\":true") != std::string::npos);
    }

    // Non-finite / error callable operators.
    {
        CalibrationInput in;
        in.problem.dim = 2;
        in.problem.eval = eval_nan_operator;
        in.problem.ctx = nullptr;
        std::vector<double> h0 = {0.0, 0.0};
        in.h0 = h0.data();
        in.h0_len = 2;
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::NoDataNonFinite);
        CHECK(a.reason == "NODATA:non-finite");
        CHECK(a.nonfinite);
    }
    {
        CalibrationInput in;
        in.problem.dim = 2;
        in.problem.eval = eval_error_operator;
        in.problem.ctx = nullptr;
        std::vector<double> h0 = {0.0, 0.0};
        in.h0 = h0.data();
        in.h0_len = 2;
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::NoDataOperatorError);
        CHECK(a.reason == "NODATA:operator-error");
    }

    // Too few iterations on trace.
    {
        TraceData t = trace_scalar_picard(0.5, 1.0, 0.0, 2);
        StabilityAnalysis a = analyze(t.input(), ac);
        CHECK(a.status == Status::NoDataTooFewIterations);
        CHECK(a.reason == "NODATA:too-few-iterations");
    }

    // Insufficient operator evaluation budget.
    {
        LinCtx ctx;
        ctx.dim = 1;
        ctx.a = {0.5};
        ctx.b = {0.5};
        CalibrationInput in;
        in.problem.dim = 1;
        in.problem.eval = eval_lin;
        in.problem.ctx = &ctx;
        double h0 = 0.0;
        in.h0 = &h0;
        in.h0_len = 1;
        AnalyzerConfig tiny = default_analyzer_config();
        tiny.eval_budget = 2;
        StabilityAnalysis a = analyze(in, tiny);
        CHECK(a.status == Status::NoDataBudgetExhausted);
        CHECK(a.reason == "NODATA:budget-exhausted");
    }

    // Degenerate / static traces.
    {
        TraceData t;
        t.dim = 1;
        t.n_rows = 1;
        for (int32_t k = 0; k < 8; ++k) {
            t.h.push_back(1.0);
            t.f.push_back(1.0);
        }
        StabilityAnalysis a = analyze(t.input(), ac);
        CHECK(a.status == Status::NoDataDegenerate);
        CHECK(a.reason == "NODATA:degenerate-trace");
        CHECK(a.degenerate);
    }
    {
        TraceData t;
        t.dim = 1;
        t.n_rows = 1;
        for (int32_t k = 0; k < 8; ++k) {
            t.h.push_back(1.0);
            t.f.push_back(0.5);
        }
        StabilityAnalysis a = analyze(t.input(), ac);
        CHECK(a.status == Status::NoDataDegenerate);
        CHECK(a.degenerate);
    }
    {
        TraceData t;
        t.dim = 1;
        t.n_rows = 1;
        for (int32_t k = 0; k < 8; ++k) {
            t.h.push_back(0.0);
            t.f.push_back(0.0);
        }
        StabilityAnalysis a = analyze(t.input(), ac);
        CHECK(a.status == Status::NoDataDegenerate);
        CHECK(a.degenerate);
    }

    // Empty / invalid input and guards.
    {
        CalibrationInput empty;
        StabilityAnalysis a = analyze(empty, ac);
        CHECK(a.status == Status::NoDataEmpty);
        CHECK(a.reason == "NODATA:empty-trace");
    }
    {
        CalibrationInput in;
        in.trace.dim = 1;
        in.trace.n_samples = 4;
        in.trace.h = nullptr;
        in.trace.f = nullptr;
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::NoDataInvalidConfig);
    }
    {
        TraceData t = trace_hetero_rows_picard(6);
        t.row_map[2] = 2; // non-contiguous / gap map
        StabilityAnalysis a = analyze(t.input(), ac);
        CHECK(a.status == Status::NoDataInvalidConfig);
        CHECK(a.reason == "NODATA:invalid-config");
    }
    {
        TraceData t = trace_scalar_picard(0.5, 1.0, 0.0, 8);
        CalibrationInput in = t.input();
        in.trace.dim = kHardMaxDim + 1;
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::NoDataInvalidConfig);
    }
    {
        CalibrationInput in;
        in.problem.dim = 1;
        in.problem.eval = eval_nonlinear_scalar;
        in.problem.ctx = nullptr;
        double h0 = 0.0;
        in.h0 = &h0;
        in.h0_len = 2; // mismatch
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::NoDataInvalidConfig);
    }
    {
        TraceData t = trace_scalar_picard(0.5, 1.0, 0.0, 8);
        AnalyzerConfig bad = ac;
        bad.min_steps = 1;
        StabilityAnalysis a = analyze(t.input(), bad);
        CHECK(a.status == Status::NoDataInvalidConfig);
        CHECK(a.reason == "NODATA:invalid-config");
    }
    {
        RecommendConfig bad = rc;
        bad.eval_budget = 0;
        Recommendation rec = recommend(StabilityAnalysis(), bad);
        CHECK(rec.status == Status::NoDataInvalidConfig);
    }
    {
        // Directional probe path for dim > kMaxJacobianDim, bounded by budget.
        LinCtx ctx;
        ctx.dim = 20;
        ctx.a.assign(400, 0.0);
        ctx.b.assign(20, 0.0);
        for (int32_t i = 0; i < 20; ++i) {
            ctx.a[static_cast<size_t>(i) * 20u + static_cast<size_t>(i)] =
                    (i == 17) ? 0.9 : 0.2;
            ctx.b[static_cast<size_t>(i)] = 0.1;
        }
        std::vector<double> h0(20, 0.0);
        CalibrationInput in;
        in.problem.dim = 20;
        in.problem.eval = eval_lin;
        in.problem.ctx = &ctx;
        in.h0 = h0.data();
        in.h0_len = 20;
        AnalyzerConfig cfg = default_analyzer_config();
        cfg.eval_budget = 32;
        cfg.max_steps = 64;
        cfg.max_probe_directions = 4;
        StabilityAnalysis a = analyze(in, cfg);
        CHECK(a.status == Status::Ok);
        CHECK(a.method == "operator-picard+probe");
        CHECK(a.probe_evaluations == 4);
        CHECK(a.evaluations_used <= cfg.eval_budget);
        CHECK(finite_num(a.lipschitz_proxy));
        CHECK(a.lipschitz_proxy > 0.0);
    }
}

void test_mode_comparison() {
    std::printf("[SECTION] SYNTHETIC recommended vs default/Banach/Heun/Anderson controls\n");
    std::printf("  (equal evaluation budget B=9; residuals computed from synthetic operators)\n");

    LinCtx slow_ctx;
    slow_ctx.dim = 1;
    slow_ctx.a = {0.9};
    slow_ctx.b = {0.1};
    std::vector<double> h0_scalar = {0.0};

    LinCtx fast_ctx;
    fast_ctx.dim = 1;
    fast_ctx.a = {0.2};
    fast_ctx.b = {0.8};

    LinCtx ill_ctx;
    ill_ctx.dim = 2;
    ill_ctx.a = {0.1, 0.0, 0.0, 0.99};
    ill_ctx.b = {0.9, 0.01};
    std::vector<double> h0_2 = {0.0, 0.0};

    LinCtx rot_ctx;
    rot_ctx.dim = 2;
    {
        const double q = 0.8;
        const double th = 2.0 * kPi / 3.0;
        rot_ctx.a = {q * std::cos(th), -q * std::sin(th),
                     q * std::sin(th), q * std::cos(th)};
        rot_ctx.b = {0.0, 0.0};
    }
    std::vector<double> h0_rot = {1.0, 0.0};

    struct CompareCase {
        const char * name;
        int32_t dim;
        EvalFn fn;
        void * ctx;
        std::vector<double> h0;
        bool graph_change;
        double target;
    };
    std::vector<CompareCase> cases = {
        {"slow0.9", 1, eval_lin, &slow_ctx, h0_scalar, false, 1e-6},
        {"fast0.2", 1, eval_lin, &fast_ctx, h0_scalar, false, 1e-6},
        {"illcond", 2, eval_lin, &ill_ctx, h0_2, true, 1e-6},
        {"rot0.8@120", 2, eval_lin, &rot_ctx, h0_rot, false, 1e-6},
    };

    int wins_vs_default = 0;
    int ties_vs_default = 0;
    int losses_vs_default = 0;
    int research_wins = 0;
    int research_ties = 0;
    int research_losses = 0;

    for (const CompareCase & c : cases) {
        // Build a 24-sample Picard trace for calibration.
        std::vector<double> hh, ff;
        std::vector<double> x = c.h0;
        for (int32_t k = 0; k < 24; ++k) {
            for (int32_t i = 0; i < c.dim; ++i) hh.push_back(x[static_cast<size_t>(i)]);
            std::vector<double> y(static_cast<size_t>(c.dim), 0.0);
            c.fn(x.data(), y.data(), c.dim, c.ctx);
            for (int32_t i = 0; i < c.dim; ++i) ff.push_back(y[static_cast<size_t>(i)]);
            x = y;
        }
        TraceData t;
        t.dim = c.dim;
        t.n_rows = 1;
        t.h = hh;
        t.f = ff;
        const CalibrationInput in = t.input();
        AnalyzerConfig ac = default_analyzer_config();
        ac.target_tol = c.target;
        ac.max_steps = 64;
        RecommendConfig rc = default_recommend_config();
        const int64_t total_budget = 9;
        rc.eval_budget = static_cast<int32_t>(total_budget - 1); // loop evals; final residual eval extra
        rc.target_tol = c.target;
        rc.allow_graph_change = c.graph_change;
        Report rep = analyze_and_recommend(in, ac, rc);
        CHECK(rep.analysis.status == Status::Ok);
        CHECK(rep.recommendation.status == Status::Ok);
        const Recommendation & rec = rep.recommendation;
        CHECK(rec.params.n_loops >= 1 && rec.params.n_loops <= 8);
        CHECK(rec.params.alpha0 >= 0.01 && rec.params.alpha0 <= 1.0);
        CHECK(rec.params.gamma >= 0.01 && rec.params.gamma <= 1.0);
        CHECK((rec.params.gamma >= 0.999999 && rec.params.schedule == Schedule::Constant) ||
              (rec.params.gamma < 0.999999 &&
               rec.params.schedule == Schedule::GeometricDecay));
        CHECK(rec.params.early_exit_residual_tol == rc.target_tol);
        if (!c.graph_change) {
            CHECK(rec.mode != RecommendedMode::Anderson);
            CHECK(!rec.requires_graph_change);
        }
        int64_t expected_cost = 1;
        if (rec.mode == RecommendedMode::HeunRk2Midpoint) {
            expected_cost = (rec.params.n_loops <= 1) ? 1 : 2LL * rec.params.n_loops;
        } else if (rec.mode == RecommendedMode::Rk4Residual) {
            expected_cost = (rec.params.n_loops <= 1) ? 1 : 4LL * rec.params.n_loops;
        } else if (rec.mode == RecommendedMode::Anderson) {
            expected_cost = static_cast<int64_t>(rec.params.n_loops) + 1;
        } else if (rec.mode != RecommendedMode::Off) {
            expected_cost = rec.params.n_loops;
        }
        CHECK(rec.estimated_evaluation_cost == expected_cost);

        // Recommended plan (uses <= B evaluations; early exit / fewer loops is
        // part of the recommendation) and matched controls at equal budget cap B.
        LoopRun rec_plan = run_recommendation(rec, c.fn, c.ctx, c.dim, c.h0,
                                              total_budget);
        CHECK(rec_plan.evals <= total_budget);
        if (rec.reaches_target) {
            CHECK_MSG(rec_plan.residual <= c.target * 10.0 + 1e-15,
                      "recommended plan should reach target on linear fixture");
        }

        LoopRun ctrl_default = run_looped_mode(RecommendedMode::AnchoredBanachCore, 8,
                                               0.35, 0.65, c.fn, c.ctx, c.dim, c.h0,
                                               total_budget);
        LoopRun ctrl_banach = run_looped_mode(RecommendedMode::AnchoredBanachCore, 8,
                                              1.0, 1.0, c.fn, c.ctx, c.dim, c.h0,
                                              total_budget);
        LoopRun ctrl_heun = run_looped_mode(RecommendedMode::HeunRk2Midpoint, 4,
                                            1.0, 1.0, c.fn, c.ctx, c.dim, c.h0,
                                            total_budget);
        LoopRun ctrl_anderson = run_implicit_control(il::Mode::Anderson, 8, 1.0, 4,
                                                     0.0, c.fn, c.ctx, c.dim, c.h0);

        std::printf("  %-11s rec_plan=%.3e(e%lld,%s) default=%.3e(e%lld) "
                    "banach=%.3e(e%lld) heun=%.3e(e%lld) anderson=%.3e(e%lld)\n",
                    c.name, rec_plan.residual, static_cast<long long>(rec_plan.evals),
                    rec.mode_name.c_str(), ctrl_default.residual,
                    static_cast<long long>(ctrl_default.evals), ctrl_banach.residual,
                    static_cast<long long>(ctrl_banach.evals), ctrl_heun.residual,
                    static_cast<long long>(ctrl_heun.evals), ctrl_anderson.residual,
                    static_cast<long long>(ctrl_anderson.evals));

        // Recommended plan must beat the shipped default, plain Banach and Heun
        // controls on these fixtures, using no more than the common B budget.
        CHECK_MSG(rec_plan.residual <= ctrl_default.residual,
                  "recommended plan should not be worse than default");
        CHECK_MSG(rec_plan.residual <= ctrl_banach.residual,
                  "recommended plan should not be worse than plain Banach");
        CHECK_MSG(rec_plan.residual <= ctrl_heun.residual,
                  "recommended plan should not be worse than Heun");
        CHECK(rec_plan.evals <= total_budget);
        if (rec_plan.residual < ctrl_default.residual * (1.0 - 1e-12)) {
            ++wins_vs_default;
        } else if (rec_plan.residual <= ctrl_default.residual * (1.0 + 1e-9)) {
            ++ties_vs_default;
        } else {
            ++losses_vs_default;
        }
        // Honest comparison against the strongest of the three specialized controls.
        const double best_research = std::min(ctrl_banach.residual,
                                              std::min(ctrl_heun.residual,
                                                       ctrl_anderson.residual));
        if (rec_plan.residual < best_research * (1.0 - 1e-12)) {
            ++research_wins;
        } else if (rec_plan.residual <= best_research * (1.0 + 1e-9) ||
                   (rec_plan.residual <= 1e-12 && best_research <= 1e-12)) {
            ++research_ties;
        } else {
            ++research_losses;
        }
    }
    std::printf("  summary vs default: wins=%d ties=%d losses=%d | vs best specialized: "
                "wins=%d ties=%d losses=%d\n",
                wins_vs_default, ties_vs_default, losses_vs_default,
                research_wins, research_ties, research_losses);
    CHECK(wins_vs_default >= 1);
    CHECK(losses_vs_default == 0);
    // Honest parity/negative: Anderson is not always beaten (and sometimes is
    // the chosen mode only behind requires_graph_change); report ties/losses.
    CHECK(research_ties + research_losses >= 1);

    // Honest negative: divergent operator gets an OFF refusal, and a looping
    // control diverges (residual grows) on the same fixture.
    {
        LinCtx div_ctx;
        div_ctx.dim = 1;
        div_ctx.a = {2.0};
        div_ctx.b = {1.0};
        std::vector<double> h0 = {0.0};
        std::vector<double> hh, ff;
        double x = 0.0;
        for (int32_t k = 0; k < 12; ++k) {
            hh.push_back(x);
            const double y = 2.0 * x + 1.0;
            ff.push_back(y);
            x = y;
        }
        TraceData t;
        t.dim = 1;
        t.n_rows = 1;
        t.h = hh;
        t.f = ff;
        CalibrationInput in = t.input();
        AnalyzerConfig ac = default_analyzer_config();
        ac.max_steps = 32;
        RecommendConfig rc = default_recommend_config();
        rc.eval_budget = 8;
        Report rep = analyze_and_recommend(in, ac, rc);
        CHECK(rep.analysis.status == Status::RedDivergence);
        CHECK(rep.recommendation.mode == RecommendedMode::Off);
        CHECK(!rep.recommendation.safe);
        LoopRun loopy = run_looped_mode(RecommendedMode::AnchoredBanachCore, 4,
                                        1.0, 1.0, eval_lin, &div_ctx, 1, h0, 9);
        CHECK_MSG(loopy.residual > rep.analysis.initial_residual,
                  "negative result: looping a divergent operator grows residual");
        std::printf("  divergent negative: rec=%s safe=%d loop_banach_res=%.3e initial=%.3e\n",
                    rep.recommendation.reason.c_str(),
                    rep.recommendation.safe ? 1 : 0, loopy.residual,
                    rep.analysis.initial_residual);
        CHECK(verify_receipt(rep));
    }
}

void test_rk4_mode_comparison() {
    std::printf("[SECTION] RK4 mode 4 equal-budget parity/negatives (SYNTHETIC)\n");
    AnalyzerConfig ac = default_analyzer_config();
    ac.max_steps = 64;
    ac.target_tol = 1e-6;

    LinCtx slow_ctx;
    slow_ctx.dim = 1;
    slow_ctx.a = {0.9};
    slow_ctx.b = {0.1};
    std::vector<double> h0_scalar = {0.0};

    LinCtx fast_ctx;
    fast_ctx.dim = 1;
    fast_ctx.a = {0.2};
    fast_ctx.b = {0.8};

    LinCtx ill_ctx;
    ill_ctx.dim = 2;
    ill_ctx.a = {0.1, 0.0, 0.0, 0.99};
    ill_ctx.b = {0.9, 0.01};
    std::vector<double> h0_2 = {0.0, 0.0};

    LinCtx rot120_ctx;
    rot120_ctx.dim = 2;
    {
        const double q = 0.8;
        const double th = 2.0 * kPi / 3.0;
        rot120_ctx.a = {q * std::cos(th), -q * std::sin(th),
                        q * std::sin(th), q * std::cos(th)};
        rot120_ctx.b = {0.0, 0.0};
    }
    std::vector<double> h0_rot = {1.0, 0.0};

    LinCtx rot150_ctx;
    rot150_ctx.dim = 2;
    {
        const double q = 0.8;
        const double th = 5.0 * kPi / 6.0; // 150 degrees; RK4 is grid-best here
        rot150_ctx.a = {q * std::cos(th), -q * std::sin(th),
                        q * std::sin(th), q * std::cos(th)};
        rot150_ctx.b = {0.0, 0.0};
    }

    struct Rk4Case {
        const char * name;
        int32_t dim;
        EvalFn fn;
        void * ctx;
        std::vector<double> h0;
        bool contraction;
    };
    const std::vector<Rk4Case> cases = {
        {"slow0.9", 1, eval_lin, &slow_ctx, h0_scalar, true},
        {"fast0.2", 1, eval_lin, &fast_ctx, h0_scalar, true},
        {"illcond", 2, eval_lin, &ill_ctx, h0_2, true},
        {"rot0.8@120", 2, eval_lin, &rot120_ctx, h0_rot, false},
        {"rot0.8@150", 2, eval_lin, &rot150_ctx, h0_rot, false},
    };

    const int64_t total_budget = 9; // loop evals (8) + final residual evaluation
    int rk4_wins = 0;
    int rk4_ties = 0;
    int rk4_losses = 0;
    for (const Rk4Case & c : cases) {
        std::vector<double> hh, ff;
        std::vector<double> x = c.h0;
        for (int32_t k = 0; k < 24; ++k) {
            for (int32_t i = 0; i < c.dim; ++i) hh.push_back(x[static_cast<size_t>(i)]);
            std::vector<double> y(static_cast<size_t>(c.dim), 0.0);
            c.fn(x.data(), y.data(), c.dim, c.ctx);
            for (int32_t i = 0; i < c.dim; ++i) ff.push_back(y[static_cast<size_t>(i)]);
            x = y;
        }
        TraceData t;
        t.dim = c.dim;
        t.n_rows = 1;
        t.h = hh;
        t.f = ff;
        const CalibrationInput in = t.input();
        StabilityAnalysis a = analyze(in, ac);
        CHECK(a.status == Status::Ok);
        CHECK(finite_num(a.initial_residual));

        // Equal-budget controls: Heun 2*4=8, RK4 4*2=8, plain Banach 8*1=8
        // loop evaluations, each followed by one final residual evaluation.
        LoopRun ctrl_banach = run_looped_mode(RecommendedMode::AnchoredBanachCore, 8,
                                              1.0, 1.0, c.fn, c.ctx, c.dim, c.h0,
                                              total_budget);
        LoopRun ctrl_heun = run_looped_mode(RecommendedMode::HeunRk2Midpoint, 4,
                                            1.0, 1.0, c.fn, c.ctx, c.dim, c.h0,
                                            total_budget);
        LoopRun ctrl_rk4 = run_looped_mode(RecommendedMode::Rk4Residual, 2,
                                           1.0, 1.0, c.fn, c.ctx, c.dim, c.h0,
                                           total_budget);
        CHECK(ctrl_banach.evals <= total_budget);
        CHECK(ctrl_heun.evals <= total_budget);
        CHECK(ctrl_rk4.evals <= total_budget);
        CHECK(finite_num(ctrl_rk4.residual));
        CHECK_MSG(ctrl_rk4.residual < a.initial_residual,
                  "RK4 with 2 passes should contract these linear fixtures");
        if (c.contraction) {
            // Honest negative: four evaluations per pass makes RK4 lose to
            // plain Banach at equal total evaluation budget on contractions.
            CHECK_MSG(ctrl_rk4.residual >= ctrl_banach.residual,
                      "RK4 should honestly lose equal-budget Banach on contractions");
        }
        if (std::strcmp(c.name, "rot0.8@150") == 0) {
            // On this oscillatory fixture RK4 beats both simpler controls at
            // equal evaluation budget (and is selected by the recommender).
            CHECK_MSG(ctrl_rk4.residual < ctrl_banach.residual,
                      "RK4 should beat Banach on rot150");
            CHECK_MSG(ctrl_rk4.residual < ctrl_heun.residual,
                      "RK4 should beat Heun on rot150");
        }
        const double best_simple = std::min(ctrl_banach.residual, ctrl_heun.residual);
        if (ctrl_rk4.residual < best_simple * (1.0 - 1e-12)) {
            ++rk4_wins;
        } else if (ctrl_rk4.residual <= best_simple * (1.0 + 1e-9)) {
            ++rk4_ties;
        } else {
            ++rk4_losses;
        }
        std::printf("  %-11s rk4=%.3e(e%lld) banach=%.3e(e%lld) heun=%.3e(e%lld) "
                    "init=%.3e\n",
                    c.name, ctrl_rk4.residual, static_cast<long long>(ctrl_rk4.evals),
                    ctrl_banach.residual, static_cast<long long>(ctrl_banach.evals),
                    ctrl_heun.residual, static_cast<long long>(ctrl_heun.evals),
                    a.initial_residual);
    }
    std::printf("  RK4 equal-budget parity vs best of plain Banach/Heun: "
                "wins=%d ties=%d losses=%d\n", rk4_wins, rk4_ties, rk4_losses);
    CHECK(rk4_wins >= 1);
    CHECK(rk4_losses >= 1); // honest negative on contractions

    // Recommender includes RK4 as shipped mode 4 when the budget allows four
    // evaluations per pass; rot150 is grid-selected with cost 4*n_loops.
    {
        std::vector<double> hh, ff;
        std::vector<double> x = h0_rot;
        for (int32_t k = 0; k < 24; ++k) {
            for (int32_t i = 0; i < 2; ++i) hh.push_back(x[static_cast<size_t>(i)]);
            std::vector<double> y(2, 0.0);
            eval_lin(x.data(), y.data(), 2, &rot150_ctx);
            for (int32_t i = 0; i < 2; ++i) ff.push_back(y[static_cast<size_t>(i)]);
            x = y;
        }
        TraceData t;
        t.dim = 2;
        t.n_rows = 1;
        t.h = hh;
        t.f = ff;
        const CalibrationInput in = t.input();
        RecommendConfig rc = default_recommend_config();
        rc.eval_budget = 8;
        rc.target_tol = 1e-6;
        rc.allow_graph_change = false;
        Report rep = analyze_and_recommend(in, ac, rc);
        CHECK(rep.analysis.status == Status::Ok);
        const Recommendation & rec = rep.recommendation;
        CHECK(rec.status == Status::Ok);
        CHECK(rec.mode == RecommendedMode::Rk4Residual);
        CHECK(rec.mode_name == "rk4-residual");
        CHECK(rec.looped_transformer_mode == 4);
        CHECK(!rec.requires_graph_change);
        CHECK(rec.safe);
        CHECK(rec.estimated_evaluation_cost == 8);
        CHECK(rec.params.n_loops == 2);
        CHECK(rec.params.core_evaluations_per_step == 4);
        CHECK(rec.prediction_basis == "linear-eigen-rk4-surrogate");
        CHECK(rep.canonical_json.find(
                      "\"mode\":5,\"mode_name\":\"rk4-residual\","
                      "\"looped_transformer_mode\":4") != std::string::npos);
        CHECK(verify_receipt(rep));
        // Actual RK4 simulation matches the linear-eigen surrogate closely.
        LoopRun actual = run_recommendation(rec, eval_lin, &rot150_ctx, 2, h0_rot,
                                            total_budget);
        CHECK(actual.evals <= total_budget);
        CHECK(finite_num(actual.residual));
        CHECK(near(actual.residual, rec.predicted_final_residual,
                   1e-9 * (1.0 + rec.predicted_final_residual)));
        CHECK(rec.estimated_evaluation_cost <= rc.eval_budget);

        // Additive opt-out preserves the old modes-0..3 recommendation surface.
        RecommendConfig no_rk4 = rc;
        no_rk4.allow_rk4 = false;
        Report rep_no = analyze_and_recommend(in, ac, no_rk4);
        CHECK(rep_no.recommendation.status == Status::Ok);
        CHECK(rep_no.recommendation.mode != RecommendedMode::Rk4Residual);
        CHECK(rep_no.recommendation.mode == RecommendedMode::HeunRk2Midpoint);
        CHECK(rep_no.recommendation.looped_transformer_mode <= 3);
        CHECK(rep_no.canonical_json.find("\"mode_name\":\"rk4-residual\"") ==
              std::string::npos);
        CHECK(verify_receipt(rep_no));

        // Budget feasibility: 7 loop evals cannot fit RK4 (needs >=8 for two
        // passes), so it is not a candidate; 8 evals makes it selectable.
        RecommendConfig tight = rc;
        tight.eval_budget = 7;
        tight.allow_heun = false;
        tight.allow_nesterov = false;
        tight.allow_off = false;
        tight.min_loops = 2;
        tight.max_loops = 2;
        Report rep_tight = analyze_and_recommend(in, ac, tight);
        CHECK(rep_tight.recommendation.status == Status::Ok);
        CHECK(rep_tight.recommendation.mode != RecommendedMode::Rk4Residual);
        tight.eval_budget = 8;
        Report rep_fit = analyze_and_recommend(in, ac, tight);
        CHECK(rep_fit.recommendation.status == Status::Ok);
        CHECK(rep_fit.recommendation.mode == RecommendedMode::Rk4Residual);
        CHECK(rep_fit.recommendation.estimated_evaluation_cost == 8);
        CHECK(rep_fit.recommendation.estimated_evaluation_cost <= tight.eval_budget);
        CHECK(verify_receipt(rep_fit));
    }

    // Mode 4 must not alter receipt tamper detection.
    {
        std::vector<double> hh, ff;
        double x = 0.0;
        for (int32_t k = 0; k < 12; ++k) {
            hh.push_back(x);
            const double y = 0.5 * x + 0.5;
            ff.push_back(y);
            x = y;
        }
        TraceData t;
        t.dim = 1;
        t.n_rows = 1;
        t.h = hh;
        t.f = ff;
        RecommendConfig rc = default_recommend_config();
        rc.eval_budget = 8;
        Report rep = analyze_and_recommend(t.input(), ac, rc);
        CHECK(verify_receipt(rep));
        Report tampered = rep;
        tampered.recommendation.mode = RecommendedMode::Rk4Residual;
        tampered.recommendation.mode_name = mode_name(RecommendedMode::Rk4Residual);
        CHECK(!verify_receipt(tampered));
    }
}

void test_receipt_determinism_tamper() {
    std::printf("[SECTION] canonical JSON / SHA receipt / determinism / tamper\n");
    TraceData t = trace_scalar_picard(0.5, 1.0, 0.0, 16);
    const CalibrationInput in = t.input();
    AnalyzerConfig ac = default_analyzer_config();
    RecommendConfig rc = default_recommend_config();
    rc.eval_budget = 8;
    Report a = analyze_and_recommend(in, ac, rc);
    Report b = analyze_and_recommend(in, ac, rc);
    CHECK(a.canonical_json == b.canonical_json);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.receipt_sha256.size() == 64u);
    CHECK(a.receipt_sha256 == sha256_hex(a.canonical_json));
    CHECK(a.canonical_json.find("\"schema\":\"cyber-llama.loop-stability-analyzer.v1\"") !=
          std::string::npos);
    CHECK(a.canonical_json.find("\"receipt_version\":1") != std::string::npos);
    CHECK(a.canonical_json.find("\"execution_class\":\"classical-cpu-deterministic\"") !=
          std::string::npos);
    CHECK(a.canonical_json.find("\"evidence_label\":\"SYNTHETIC\"") != std::string::npos);
    CHECK(a.canonical_json.find("nan") == std::string::npos);
    CHECK(a.canonical_json.find("inf") == std::string::npos);
    CHECK(verify_receipt(a));

    // Deterministic operator probing also identical.
    LinCtx ctx;
    ctx.dim = 2;
    ctx.a = {0.1, 0.0, 0.0, 0.99};
    ctx.b = {0.9, 0.01};
    std::vector<double> h0 = {0.0, 0.0};
    CalibrationInput op_in;
    op_in.problem.dim = 2;
    op_in.problem.eval = eval_lin;
    op_in.problem.ctx = &ctx;
    op_in.h0 = h0.data();
    op_in.h0_len = 2;
    AnalyzerConfig op_cfg = default_analyzer_config();
    op_cfg.eval_budget = 32;
    Report op1 = analyze_and_recommend(op_in, op_cfg, rc);
    Report op2 = analyze_and_recommend(op_in, op_cfg, rc);
    CHECK(op1.canonical_json == op2.canonical_json);
    CHECK(op1.receipt_sha256 == op2.receipt_sha256);
    CHECK(op1.analysis.evaluations_used == op2.analysis.evaluations_used);
    CHECK(verify_receipt(op1));

    // Tamper detection on every material part of the report.
    {
        Report tampered = a;
        tampered.analysis.final_residual += 1.0;
        CHECK(!verify_receipt(tampered));
    }
    {
        Report tampered = a;
        tampered.analysis.contraction_estimate = 0.123;
        CHECK(!verify_receipt(tampered));
    }
    {
        Report tampered = a;
        tampered.analysis.evidence_label = "REAL";
        CHECK(!verify_receipt(tampered));
    }
    {
        Report tampered = a;
        tampered.recommendation.mode = RecommendedMode::Anderson;
        CHECK(!verify_receipt(tampered));
    }
    {
        Report tampered = a;
        tampered.recommendation.params.n_loops += 1;
        CHECK(!verify_receipt(tampered));
    }
    {
        Report tampered = a;
        tampered.canonical_json = flip_char(tampered.canonical_json,
                                            tampered.canonical_json.size() / 2u);
        CHECK(!verify_receipt(tampered));
    }
    {
        Report tampered = a;
        tampered.receipt_sha256[0] = (tampered.receipt_sha256[0] == 'a') ? 'b' : 'a';
        CHECK(!verify_receipt(tampered));
    }
    {
        Report tampered = a;
        tampered.receipt_sha256.clear();
        CHECK(!verify_receipt(tampered));
    }
    {
        Report empty;
        CHECK(!verify_receipt(empty));
    }

    // Custom evidence label is preserved and hashed.
    AnalyzerConfig labeled = ac;
    labeled.evidence_label = "SYNTHETIC-R320";
    Report rl = analyze_and_recommend(in, labeled, rc);
    CHECK(rl.analysis.evidence_label == "SYNTHETIC-R320");
    CHECK(rl.canonical_json.find("\"evidence_label\":\"SYNTHETIC-R320\"") !=
          std::string::npos);
    CHECK(verify_receipt(rl));
}

} // namespace

int main() {
    std::printf("loop_stability_analyzer unit test (SYNTHETIC FIXTURES ONLY, classical CPU)\n");
    test_meta_and_sha();
    test_contraction_slow_fast();
    test_ill_conditioned();
    test_oscillatory_rotation();
    test_nonlinear();
    test_heterogeneous_rows();
    test_divergence_and_typed_errors();
    test_mode_comparison();
    test_rk4_mode_comparison();
    test_receipt_determinism_tamper();
    std::printf("%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
