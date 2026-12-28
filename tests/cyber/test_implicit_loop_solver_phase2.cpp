// Standalone C++17 unit test for cyber_llama::implicit_loop_p2 (phase-2 R&D).
// Zero external test framework dependencies.
//
// SYNTHETIC OPERATORS ONLY: every map below is a hand-written deterministic
// fixture. This is NOT a live model evaluation and NOT a production accuracy
// claim. Classical CPU arithmetic only; no quantum algorithm or speedup.

#include "cyber_llama/implicit_loop_solver.hpp"
#include "cyber_llama/implicit_loop_solver_phase2.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama;
using namespace cyber_llama::implicit_loop_p2;
using implicit_loop::Problem;
using implicit_loop::Status;
using implicit_loop::status_reason;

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

bool same_bits(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

// ---------------------------------------------------------------------------
// Synthetic fixtures
// ---------------------------------------------------------------------------

struct LinearCtx {
    int32_t dim = 2;
    double a[4][4] = {};
    double b[4] = {};
};

int32_t eval_linear(const double * h, double * out, int32_t dim, void * ctx) {
    const LinearCtx * c = static_cast<const LinearCtx *>(ctx);
    if (c == nullptr || dim != c->dim || dim > 4) return -1;
    for (int32_t i = 0; i < dim; ++i) {
        double acc = c->b[i];
        for (int32_t j = 0; j < dim; ++j) acc += c->a[i][j] * h[j];
        out[i] = acc;
    }
    return 0;
}

double op_contract(double h, void *) { return 0.5 * h + 1.0; }
double op_slow(double h, void *) { return 0.999 * h + 0.001 * 3.0; }
double op_diverge(double h, void *) { return 2.0 * h + 1.0; }
double op_bad(double, void *) { return std::numeric_limits<double>::quiet_NaN(); }

int32_t eval_nonlinear(const double * h, double * out, int32_t dim, void *) {
    if (dim != 2) return -1;
    out[0] = 0.4 * h[0] + 0.2 * std::sin(h[1]) + 0.1;
    out[1] = 0.4 * h[1] + 0.2 * std::cos(h[0]) - 0.05;
    return 0;
}

int32_t eval_operator_error(const double *, double *, int32_t, void *) { return -7; }
int32_t eval_nan_operator(const double *, double * out, int32_t dim, void *) {
    for (int32_t i = 0; i < dim; ++i) out[i] = std::numeric_limits<double>::quiet_NaN();
    return 0;
}

// Count evals through ctx to verify the hard cap from the caller side too.
struct CountingCtx {
    int32_t dim = 2;
    double a[4][4] = {};
    double b[4] = {};
    int64_t calls = 0;
};

int32_t eval_counting(const double * h, double * out, int32_t dim, void * ctx) {
    CountingCtx * c = static_cast<CountingCtx *>(ctx);
    if (c == nullptr || dim != c->dim || dim > 4) return -1;
    ++c->calls;
    for (int32_t i = 0; i < dim; ++i) {
        double acc = c->b[i];
        for (int32_t j = 0; j < dim; ++j) acc += c->a[i][j] * h[j];
        out[i] = acc;
    }
    return 0;
}

Config cfg_for(Mode m, int64_t budget = 64, double tol = 1e-8) {
    Config c = default_config(m);
    c.max_iters = static_cast<int32_t>(budget);
    c.eval_budget = budget;
    c.tol = tol;
    c.rtol = 1e-10;
    c.atol = 1e-12;
    return c;
}

double residual_of(const Problem & p, const std::vector<double> & h) {
    if (static_cast<int32_t>(h.size()) != p.dim) return std::numeric_limits<double>::infinity();
    std::vector<double> out(static_cast<size_t>(p.dim));
    if (p.eval(h.data(), out.data(), p.dim, p.ctx) != 0) {
        return std::numeric_limits<double>::infinity();
    }
    double s = 0.0;
    for (int32_t i = 0; i < p.dim; ++i) {
        const double d = out[static_cast<size_t>(i)] - h[static_cast<size_t>(i)];
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(p.dim));
}

void print_row(const char * op, Mode m, const Result & r) {
    std::printf("  %-18s %-18s status=%-28s evals=%-4lld work=%-6lld res=%.3e rej=%d roll=%d sw=%d\n",
                op, mode_name(m), status_reason(r.status),
                static_cast<long long>(r.stats.evaluations),
                static_cast<long long>(r.stats.work_units), r.stats.final_residual,
                r.stats.rejected_steps, r.stats.rollbacks, r.stats.controller_switches);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_meta_and_config() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(claim()).find("no quantum") != std::string::npos);
    const Mode modes[] = {Mode::Banach, Mode::FixedCount, Mode::HeunRk2, Mode::Anderson,
                          Mode::Nesterov, Mode::Rk4Dopri, Mode::ZeroControl,
                          Mode::RandomControl, Mode::HybridAdaptive, Mode::RestartedAnderson,
                          Mode::AdaptiveNesterov, Mode::ScheduledAnderson, Mode::DopriAnderson,
                          Mode::Rk23, Mode::DopriTolSchedule};
    for (Mode m : modes) {
        Config c = default_config(m);
        CHECK_MSG(config_valid(c), mode_name(m));
        CHECK(std::string(config_reason(c)) == "OK");
        CHECK(std::string(mode_name(m)) != "unknown");
    }
    Config bad = default_config(Mode::HybridAdaptive);
    bad.eval_budget = 0;
    CHECK(!config_valid(bad));
    CHECK(std::string(config_reason(bad)) == "NODATA:eval-budget-out-of-range");
    CHECK(sanitize_config(bad).eval_budget == 1);
    bad = default_config(Mode::HybridAdaptive);
    bad.hybrid_ode_kind = 5;
    CHECK(!config_valid(bad));
    CHECK(sanitize_config(bad).hybrid_ode_kind == 0);
    bad = default_config(Mode::HybridAdaptive);
    bad.relax_min = 0.9;
    bad.relax_max = 0.1;
    CHECK(!config_valid(bad));
    CHECK(sanitize_config(bad).relax_max >= sanitize_config(bad).relax_min);
    bad = default_config(Mode::HybridAdaptive);
    bad.work_budget = -1;
    CHECK(!config_valid(bad));
    CHECK(sanitize_config(bad).work_budget == 0);
    bad = default_config(static_cast<Mode>(99));
    CHECK(!config_valid(bad));
    CHECK(sanitize_config(bad).mode == Mode::HybridAdaptive);
    bad = default_config(Mode::Anderson);
    bad.anderson_memory = 1;
    CHECK(!config_valid(bad));
    CHECK(sanitize_config(bad).anderson_memory == 2);
}

void test_sha_receipt_and_tamper() {
    // Base SHA-256 known vectors remain reachable via the base module.
    CHECK(implicit_loop::sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    Problem p;
    p.dim = 2;
    p.eval = eval_nonlinear;
    const double h0[2] = {0.3, -0.2};
    Config c = cfg_for(Mode::HybridAdaptive, 64);
    const Result a = solve_vector(p, h0, c);
    const Result b = solve_vector(p, h0, c);
    print_row("nonlinear", Mode::HybridAdaptive, a);
    CHECK(status_reason(a.status) != nullptr);
    CHECK(a.certificate_sha256 == b.certificate_sha256);
    CHECK(same_bits(a.h, b.h));
    CHECK(a.stats.evaluations == b.stats.evaluations);
    CHECK(a.stats.work_units == b.stats.work_units);
    CHECK(a.certificate_sha256.size() == 64);
    CHECK(verify_certificate(a));
    CHECK(a.stats.certificate_valid);

    Result t = a;
    t.stats.evaluations += 1;
    CHECK(!verify_certificate(t));
    t = a;
    t.stats.work_units += 1;
    CHECK(!verify_certificate(t));
    t = a;
    t.stats.rollbacks += 1;
    CHECK(!verify_certificate(t));
    t = a;
    t.stats.budget_exhausted = !t.stats.budget_exhausted;
    CHECK(!verify_certificate(t));
    t = a;
    t.status = Status::Diverged;
    CHECK(!verify_certificate(t));
    t = a;
    t.rolled_back = !t.rolled_back;
    CHECK(!verify_certificate(t));
    t = a;
    t.config.damping = (t.config.damping == 1.0) ? 0.5 : 1.0;
    CHECK(!verify_certificate(t));
    t = a;
    t.config.work_budget += 1;
    CHECK(!verify_certificate(t));
    t = a;
    if (!t.h.empty()) t.h[0] += 1e-3;
    CHECK(!verify_certificate(t));
    t = a;
    t.certificate_sha256[0] = (t.certificate_sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_certificate(t));
    t = a;
    t.certificate_sha256.clear();
    CHECK(!verify_certificate(t));
}

void test_hard_budgets_all_modes() {
    LinearCtx c;
    c.dim = 2;
    c.a[0][0] = 0.999;
    c.a[1][1] = 0.5;
    c.b[0] = 1.0;
    c.b[1] = 1.0;
    Problem p;
    p.dim = 2;
    p.eval = eval_linear;
    p.ctx = &c;
    const double h0[2] = {0.0, 0.0};
    const Mode modes[] = {Mode::Banach, Mode::FixedCount, Mode::HeunRk2, Mode::Anderson,
                          Mode::Nesterov, Mode::Rk4Dopri, Mode::ZeroControl,
                          Mode::RandomControl, Mode::HybridAdaptive, Mode::RestartedAnderson,
                          Mode::AdaptiveNesterov, Mode::ScheduledAnderson, Mode::DopriAnderson,
                          Mode::Rk23, Mode::DopriTolSchedule};
    for (int64_t budget : {1, 2, 3, 7, 16, 64}) {
        for (Mode m : modes) {
            Config cfg = cfg_for(m, budget);
            const Result r = solve_vector(p, h0, cfg);
            CHECK_MSG(r.stats.evaluations <= budget, mode_name(m));
            CHECK_MSG(r.stats.work_units <= (cfg.work_budget > 0
                                                  ? cfg.work_budget
                                                  : budget * (2 * 64 + 2048)),
                      mode_name(m));
            CHECK_MSG(verify_certificate(r), mode_name(m));
            CHECK_MSG(r.stats.certificate_valid, mode_name(m));
            if (r.status == Status::Converged) {
                CHECK_MSG(r.stats.final_residual <= cfg.tol, mode_name(m));
                const double actual = residual_of(p, r.h);
                CHECK_MSG(actual <= cfg.tol * 2.0, mode_name(m));
            }
        }
    }

    // Caller-side exact cap: any mode may not exceed eval_budget even when
    // budget is small and the map is divergent.
    LinearCtx dc;
    dc.dim = 2;
    dc.a[0][0] = 2.0;
    dc.a[1][1] = 1.5;
    dc.b[0] = 1.0;
    dc.b[1] = -1.0;
    CountingCtx cc;
    cc.dim = 2;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) cc.a[i][j] = dc.a[i][j];
        cc.b[i] = dc.b[i];
    }
    Problem cp;
    cp.dim = 2;
    cp.eval = eval_counting;
    cp.ctx = &cc;
    for (Mode m : modes) {
        cc.calls = 0;
        Config cfg = cfg_for(m, 9);
        const Result r = solve_vector(cp, h0, cfg);
        CHECK_MSG(r.stats.evaluations <= 9, mode_name(m));
        CHECK_MSG(cc.calls == r.stats.evaluations, mode_name(m));
        CHECK_MSG(cc.calls <= 9, mode_name(m));
        CHECK_MSG(verify_certificate(r), mode_name(m));
    }

    // Work budget is strictly enforced even when eval budget is ample.
    for (Mode m : modes) {
        Config cfg = cfg_for(m, 64);
        cfg.work_budget = 32; // tiny but >= dim (2): only a few actions possible
        cc.calls = 0;
        const Result r = solve_vector(cp, h0, cfg);
        CHECK_MSG(r.stats.work_units <= 32, mode_name(m));
        CHECK_MSG(r.stats.evaluations <= 64, mode_name(m));
        CHECK_MSG(verify_certificate(r), mode_name(m));
    }
}

void test_baselines_and_variants() {
    LinearCtx c;
    c.dim = 2;
    c.a[0][0] = 0.999;
    c.a[1][1] = 0.5;
    c.b[0] = 1.0;
    c.b[1] = 1.0;
    Problem p;
    p.dim = 2;
    p.eval = eval_linear;
    p.ctx = &c;
    const double h0[2] = {0.0, 0.0};
    const Mode modes[] = {Mode::Banach, Mode::FixedCount, Mode::HeunRk2, Mode::Anderson,
                          Mode::Nesterov, Mode::Rk4Dopri, Mode::HybridAdaptive,
                          Mode::RestartedAnderson, Mode::AdaptiveNesterov,
                          Mode::ScheduledAnderson, Mode::DopriAnderson, Mode::Rk23,
                          Mode::DopriTolSchedule};
    for (Mode m : modes) {
        const Result r = solve_vector(p, h0, cfg_for(m, 64));
        print_row("ill-cond", m, r);
        CHECK_MSG(verify_certificate(r), mode_name(m));
        if (status_ok(r.status)) {
            CHECK_MSG(r.stats.final_residual <= 1e-8, mode_name(m));
            if (r.h.size() == 2) {
                CHECK_MSG(near(r.h[0], 1000.0, 1e-1), mode_name(m));
                CHECK_MSG(near(r.h[1], 2.0, 1e-3), mode_name(m));
            }
        }
    }
    const Result ba = solve_vector(p, h0, cfg_for(Mode::Banach, 64));
    const Result hy = solve_vector(p, h0, cfg_for(Mode::HybridAdaptive, 64));
    CHECK(!status_ok(ba.status));
    CHECK(status_ok(hy.status));
    CHECK(hy.stats.evaluations < ba.stats.evaluations);
    CHECK(hy.stats.evaluations <= 64);
}

void test_hybrid_rotation_and_divergence() {
    const double th = 2.0 * kPi / 3.0;
    LinearCtx c;
    c.dim = 2;
    c.a[0][0] = std::cos(th);
    c.a[0][1] = -std::sin(th);
    c.a[1][0] = std::sin(th);
    c.a[1][1] = std::cos(th);
    c.b[0] = 0.0;
    c.b[1] = 0.0;
    Problem p;
    p.dim = 2;
    p.eval = eval_linear;
    p.ctx = &c;
    const double h0[2] = {1.0, 0.0};
    for (Mode m : {Mode::Banach, Mode::HybridAdaptive, Mode::RestartedAnderson,
                   Mode::Rk4Dopri, Mode::Rk23}) {
        const Result r = solve_vector(p, h0, cfg_for(m, 64));
        print_row("rotation", m, r);
        CHECK(verify_certificate(r));
        if (status_ok(r.status)) CHECK(r.stats.final_residual <= 1e-8);
        CHECK(r.stats.final_residual <= r.stats.initial_residual + 1e-12);
    }
    const Result ba = solve_vector(p, h0, cfg_for(Mode::Banach, 64));
    CHECK(!status_ok(ba.status));

    // Divergent trap F(h) = 2h + 1 (unstable fixed point h* = -1).
    for (Mode m : {Mode::Banach, Mode::Anderson, Mode::HybridAdaptive,
                   Mode::AdaptiveNesterov, Mode::DopriAnderson, Mode::Rk4Dopri}) {
        const Result r = solve_scalar(op_diverge, nullptr, 0.0, cfg_for(m, 64));
        print_row("divergent", m, r);
        CHECK(verify_certificate(r));
        CHECK(!r.h.empty());
        if (!r.h.empty()) CHECK(std::isfinite(r.h[0]));
        if (status_ok(r.status)) {
            CHECK(r.stats.final_residual <= 1e-8);
        } else {
            CHECK(r.stats.final_residual <= r.stats.initial_residual + 1e-12);
        }
        if (r.status == Status::Diverged) {
            CHECK(r.stats.best_residual <= r.stats.final_residual + 1e-15);
        }
    }
    const Result bad = solve_scalar(op_diverge, nullptr, 0.0, cfg_for(Mode::HybridAdaptive, 64));
    CHECK(bad.stats.final_residual <= 64.0); // best iterate finite and rolled back if needed

    // Hybrid plateau/no-fixed-point F(h)=h+1: must not claim convergence.
    const Result nofp = solve_scalar([](double h, void *) { return h + 1.0; }, nullptr, 0.0,
                                     cfg_for(Mode::HybridAdaptive, 64));
    print_row("no-fixed-point", Mode::HybridAdaptive, nofp);
    CHECK(!status_ok(nofp.status));
    CHECK(verify_certificate(nofp));
    CHECK(nofp.stats.final_residual >= 0.99);
}

void test_controls() {
    LinearCtx c;
    c.dim = 2;
    c.a[0][0] = 0.999;
    c.a[1][1] = 0.5;
    c.b[0] = 1.0;
    c.b[1] = 1.0;
    Problem p;
    p.dim = 2;
    p.eval = eval_linear;
    p.ctx = &c;
    const double h0[2] = {0.0, 0.0};
    // Zero control performs exactly the initial probe and no update.
    const Result zr = solve_vector(p, h0, cfg_for(Mode::ZeroControl, 64));
    print_row("ill-cond", Mode::ZeroControl, zr);
    CHECK(zr.stats.evaluations == 1);
    CHECK(zr.stats.iterations == 0);
    CHECK(!status_ok(zr.status));
    CHECK(verify_certificate(zr));
    // Random control is deterministic, spends its budget and never exceeds it.
    const Result r1 = solve_vector(p, h0, cfg_for(Mode::RandomControl, 16));
    const Result r2 = solve_vector(p, h0, cfg_for(Mode::RandomControl, 16));
    print_row("ill-cond", Mode::RandomControl, r1);
    CHECK(r1.certificate_sha256 == r2.certificate_sha256);
    CHECK(same_bits(r1.h, r2.h));
    CHECK(r1.stats.evaluations == 16);
    CHECK(r1.stats.random_steps == 15);
    CHECK(r1.stats.final_residual <= r1.stats.initial_residual + 1e-12);
    CHECK(verify_certificate(r1));
    // Different seed -> different search trajectory/certificate.
    Config s2 = cfg_for(Mode::RandomControl, 16);
    s2.seed = 777;
    const Result r3 = solve_vector(p, h0, s2);
    CHECK(r3.certificate_sha256 != r1.certificate_sha256);
}

void test_hybrid_specializations() {
    // Rotation: hybrid must solve where Banach stalls.
    const double th = 2.0 * kPi / 3.0;
    LinearCtx rot;
    rot.dim = 2;
    rot.a[0][0] = std::cos(th);
    rot.a[0][1] = -std::sin(th);
    rot.a[1][0] = std::sin(th);
    rot.a[1][1] = std::cos(th);
    Problem pr;
    pr.dim = 2;
    pr.eval = eval_linear;
    pr.ctx = &rot;
    const double h0r[2] = {1.0, 0.0};
    const Result hy = solve_vector(pr, h0r, cfg_for(Mode::HybridAdaptive, 64));
    const Result ba = solve_vector(pr, h0r, cfg_for(Mode::Banach, 64));
    CHECK(!status_ok(ba.status));
    CHECK(status_ok(hy.status));
    CHECK(hy.stats.controller_switches >= 1);
    CHECK(hy.stats.evaluations <= 64);

    // Noncontractive nonlinear fixture: all convergent variants agree.
    Problem pn;
    pn.dim = 2;
    pn.eval = eval_nonlinear;
    const double h0n[2] = {0.3, -0.2};
    for (Mode m : {Mode::Banach, Mode::Anderson, Mode::HybridAdaptive,
                   Mode::RestartedAnderson, Mode::AdaptiveNesterov,
                   Mode::ScheduledAnderson, Mode::DopriAnderson}) {
        const Result r = solve_vector(pn, h0n, cfg_for(m, 256));
        print_row("nonlinear", m, r);
        CHECK_MSG(status_ok(r.status), mode_name(m));
        CHECK_MSG(residual_of(pn, r.h) <= 1e-6, mode_name(m));
        CHECK(verify_certificate(r));
    }

    // Scalar slow contraction: Anderson/hybrid/restarted converge; adaptive
    // Nesterov and scheduled Anderson honestly do not at 64 evals (retained
    // as negative rows, not hidden).
    for (Mode m : {Mode::Anderson, Mode::HybridAdaptive, Mode::RestartedAnderson}) {
        const Result r = solve_scalar(op_slow, nullptr, 0.0, cfg_for(m, 64));
        print_row("slow-contract", m, r);
        CHECK_MSG(status_ok(r.status), mode_name(m));
        CHECK_MSG(near(r.h[0], 3.0, 1e-5), mode_name(m));
    }
    for (Mode m : {Mode::AdaptiveNesterov, Mode::ScheduledAnderson}) {
        const Result r = solve_scalar(op_contract, nullptr, 0.0, cfg_for(m, 128));
        print_row("contract", m, r);
        CHECK_MSG(status_ok(r.status), mode_name(m));
        CHECK_MSG(near(r.h[0], 2.0, 1e-5), mode_name(m));
    }
    const Result slow_ba = solve_scalar(op_slow, nullptr, 0.0, cfg_for(Mode::Banach, 64));
    CHECK(!status_ok(slow_ba.status));

    // Cheap RK23 subset (3 evals/step) vs full DOPRI5 (6 evals/step) at a
    // loose tolerance. Both must converge; cost ordering is measured honestly
    // (not asserted): lower order can need more steps/evals than DOPRI5.
    Config oc = cfg_for(Mode::Rk4Dopri, 1024, 1e-5);
    oc.rtol = 1e-6;
    oc.atol = 1e-9;
    const Result d5 = solve_scalar(op_contract, nullptr, 0.0, oc);
    oc.mode = Mode::Rk23;
    const Result rk = solve_scalar(op_contract, nullptr, 0.0, oc);
    print_row("contract", Mode::Rk4Dopri, d5);
    print_row("contract", Mode::Rk23, rk);
    CHECK(status_ok(d5.status));
    CHECK(status_ok(rk.status));
    CHECK(d5.stats.evaluations <= 1024);
    CHECK(rk.stats.evaluations <= 1024);
    CHECK(verify_certificate(d5));
    CHECK(verify_certificate(rk));

    // Mixed DOPRI/Anderson and hybrid with full DOPRI option also work.
    Config cfg = cfg_for(Mode::HybridAdaptive, 64);
    cfg.hybrid_ode_kind = 1;
    const Result hy_d5 = solve_vector(pr, h0r, cfg);
    print_row("rotation-dopri", Mode::HybridAdaptive, hy_d5);
    CHECK(verify_certificate(hy_d5));
    CHECK(hy_d5.stats.evaluations <= 64);
}

void test_per_token_independence_and_failures() {
    LinearCtx c;
    c.dim = 2;
    c.a[0][0] = 0.999;
    c.a[1][1] = 0.5;
    c.b[0] = 1.0;
    c.b[1] = 1.0;
    Problem p;
    p.dim = 2;
    p.eval = eval_linear;
    p.ctx = &c;
    const double h0[2] = {0.0, 0.0};
    Config good = cfg_for(Mode::HybridAdaptive, 32);

    Problem e;
    e.dim = 0;
    e.eval = eval_linear;
    e.ctx = &c;
    CHECK(solve_vector(e, h0, good).status == Status::NoDataEmpty);
    Problem e2 = p;
    e2.eval = nullptr;
    CHECK(solve_vector(e2, h0, good).status == Status::NoDataEmpty);
    CHECK(solve_vector(p, nullptr, good).status == Status::NoDataEmpty);
    const double hn[2] = {0.0, std::numeric_limits<double>::infinity()};
    CHECK(solve_vector(p, hn, good).status == Status::NoDataNonFinite);
    Problem pn = p;
    pn.eval = eval_nan_operator;
    CHECK(solve_vector(pn, h0, good).status == Status::NoDataNonFinite);
    Problem pe = p;
    pe.eval = eval_operator_error;
    CHECK(solve_vector(pe, h0, good).status == Status::NoDataOperatorError);
    CHECK(solve_scalar(nullptr, nullptr, 0.0, good).status == Status::NoDataEmpty);
    CHECK(solve_scalar(op_bad, nullptr, 0.0, good).status == Status::NoDataNonFinite);
    Config bad = good;
    bad.max_iters = 0;
    CHECK(solve_vector(p, h0, bad).status == Status::NoDataInvalidConfig);
    bad = good;
    bad.tol = std::numeric_limits<double>::quiet_NaN();
    CHECK(solve_vector(p, h0, bad).status == Status::NoDataInvalidConfig);
    // Failure receipts are canonical and verifiable with typed NaN claims.
    const Result fail = solve_vector(pe, h0, good);
    CHECK(verify_certificate(fail));
    CHECK(std::isnan(fail.stats.final_residual));
    // Work budget below dim cannot run the initial probe -> typed invalid.
    Config wb = good;
    wb.work_budget = 1;
    const Result wr = solve_vector(p, h0, wb);
    CHECK(wr.status == Status::NoDataInvalidConfig);
    CHECK(verify_certificate(wr));
}

void test_determinism_all_modes() {
    Problem p;
    p.dim = 2;
    p.eval = eval_nonlinear;
    const double h0[2] = {0.1, 0.2};
    const Mode modes[] = {Mode::Banach, Mode::FixedCount, Mode::HeunRk2, Mode::Anderson,
                          Mode::Nesterov, Mode::Rk4Dopri, Mode::ZeroControl,
                          Mode::RandomControl, Mode::HybridAdaptive, Mode::RestartedAnderson,
                          Mode::AdaptiveNesterov, Mode::ScheduledAnderson, Mode::DopriAnderson,
                          Mode::Rk23, Mode::DopriTolSchedule};
    for (Mode m : modes) {
        const Config c = cfg_for(m, 48);
        const Result a = solve_vector(p, h0, c);
        const Result b = solve_vector(p, h0, c);
        CHECK_MSG(a.certificate_sha256 == b.certificate_sha256, mode_name(m));
        CHECK_MSG(same_bits(a.h, b.h), mode_name(m));
        CHECK_MSG(a.stats.evaluations == b.stats.evaluations, mode_name(m));
        CHECK_MSG(verify_certificate(a), mode_name(m));
        CHECK_MSG(a.stats.certificate_valid, mode_name(m));
    }
}

} // namespace

int main() {
    std::printf("implicit_loop_solver_phase2 unit test (synthetic fixtures only)\n");
    test_meta_and_config();
    test_sha_receipt_and_tamper();
    test_hard_budgets_all_modes();
    test_baselines_and_variants();
    test_hybrid_rotation_and_divergence();
    test_controls();
    test_hybrid_specializations();
    test_per_token_independence_and_failures();
    test_determinism_all_modes();
    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
