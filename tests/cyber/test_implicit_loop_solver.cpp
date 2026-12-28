// Standalone C++17 unit test for cyber_llama::implicit_loop (R308).
// Zero external test framework dependencies.
//
// SYNTHETIC OPERATORS ONLY: every map below is a hand-written deterministic
// fixture (contraction, ill-conditioned linear, rotation, divergent, nonlinear
// coupled, per-token). This is NOT a live model evaluation, NOT a benchmark and
// NOT evidence of production accuracy. Classical CPU arithmetic only: no
// quantum algorithm or speedup.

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

using namespace cyber_llama::implicit_loop;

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
// Synthetic operators (fixtures only)
// ---------------------------------------------------------------------------

double op_contract(double h, void *) { return 0.5 * h + 1.0; } // h* = 2
double op_fast(double h, void *) { return 0.1 * h; }           // h* = 0
double op_slow(double h, void *) { return 0.999 * h + 0.001 * 3.0; } // h* = 3
double op_diverge(double h, void *) { return 2.0 * h + 1.0; }
double op_bad(double, void *) { return std::numeric_limits<double>::quiet_NaN(); }

struct LinearCtx {
    int32_t dim = 2;
    double a[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
    double b[2] = {0.0, 0.0};
};

int32_t eval_linear(const double * h, double * out, int32_t dim, void * ctx) {
    const LinearCtx * c = static_cast<const LinearCtx *>(ctx);
    if (c == nullptr || dim != c->dim) return -1;
    for (int32_t i = 0; i < dim; ++i) {
        double acc = c->b[i];
        for (int32_t j = 0; j < dim; ++j) acc += c->a[i][j] * h[j];
        out[i] = acc;
    }
    return 0;
}

int32_t eval_nonlinear(const double * h, double * out, int32_t dim, void *) {
    if (dim != 2) return -1;
    out[0] = 0.4 * h[0] + 0.2 * std::sin(h[1]) + 0.1;
    out[1] = 0.4 * h[1] + 0.2 * std::cos(h[0]) - 0.05;
    return 0;
}

// Three tokens of two elements with contraction rates 0.2 / 0.5 / 0.8.
// Token t has fixed point t + 1.
int32_t eval_token(const double * h, double * out, int32_t dim, void *) {
    if (dim != 6) return -1;
    static const double rates[3] = {0.2, 0.5, 0.8};
    for (int32_t t = 0; t < 3; ++t) {
        for (int32_t j = 0; j < 2; ++j) {
            const int32_t i = 2 * t + j;
            out[i] = rates[t] * h[i] + (1.0 - rates[t]) * static_cast<double>(t + 1);
        }
    }
    return 0;
}

int32_t eval_operator_error(const double *, double *, int32_t, void *) { return -7; }

int32_t eval_nan_operator(const double *, double * out, int32_t dim, void *) {
    for (int32_t i = 0; i < dim; ++i) out[i] = std::numeric_limits<double>::quiet_NaN();
    return 0;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

Config cfg_for(Mode m, int32_t max_iters = 128, double tol = 1e-9) {
    Config c = default_config(m);
    c.max_iters = max_iters;
    c.tol = tol;
    c.rtol = 1e-10;
    c.atol = 1e-12;
    return c;
}

double residual_of_nonlinear(const std::vector<double> & h) {
    if (h.size() != 2) return std::numeric_limits<double>::infinity();
    double out[2] = {0.0, 0.0};
    if (eval_nonlinear(h.data(), out, 2, nullptr) != 0) {
        return std::numeric_limits<double>::infinity();
    }
    const double d0 = out[0] - h[0];
    const double d1 = out[1] - h[1];
    return std::sqrt((d0 * d0 + d1 * d1) / 2.0);
}

void print_row(const char * op, Mode m, const Result & r) {
    std::printf("  %-20s %-10s status=%-11s evals=%-5lld iters=%-4d res=%.3e rate=%.3f\n",
                op, mode_name(m), status_reason(r.status),
                static_cast<long long>(r.stats.evaluations), r.stats.iterations,
                r.stats.final_residual, r.stats.convergence_rate);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_meta() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(claim()).find("no quantum") != std::string::npos);
    CHECK(std::string(mode_name(Mode::Anderson)) == "anderson");
    CHECK(std::string(mode_name(Mode::Nesterov)) == "nesterov");
    CHECK(std::string(mode_name(Mode::Rk4Dopri)) == "rk4-dopri");
    CHECK(std::string(mode_name(Mode::Banach)) == "banach");
    CHECK(std::string(mode_name(Mode::HeunRk2)) == "heun-rk2");
    CHECK(std::string(mode_name(Mode::FixedCount)) == "fixed-count");
    CHECK(status_ok(Status::Converged));
    CHECK(!status_ok(Status::MaxIters));
    CHECK(!status_ok(Status::Stalled));
    CHECK(!status_ok(Status::Diverged));
    CHECK(std::string(status_reason(Status::Converged)) == "OK:converged");
    CHECK(std::string(status_reason(Status::Stalled)) == "RED:stalled-rollback");
    CHECK(std::string(status_reason(Status::Diverged)) == "RED:diverged");
    CHECK(std::string(status_reason(Status::NoDataNonFinite)) == "NODATA:non-finite");
    Config d = default_config(Mode::Rk4Dopri);
    CHECK(d.mode == Mode::Rk4Dopri);
    CHECK(config_valid(d));
    CHECK(std::string(config_reason(d)) == "OK");
}

void test_sha256() {
    // Known-answer vectors: SHA-256("") and SHA-256("abc").
    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    // Deterministic and length-sensitive.
    CHECK(sha256_hex(std::string("abc")) == sha256_hex(std::string("abc")));
    CHECK(sha256_hex(std::string("abc")) != sha256_hex(std::string("abd")));
}

void test_scalar_contraction() {
    const Mode modes[] = {Mode::Anderson, Mode::Nesterov, Mode::Banach, Mode::HeunRk2,
                          Mode::Rk4Dopri};
    for (Mode m : modes) {
        const Result r = solve_scalar(op_contract, nullptr, 0.0, cfg_for(m, 512));
        print_row("contract", m, r);
        CHECK_MSG(status_ok(r.status), mode_name(m));
        CHECK(r.h.size() == 1);
        if (r.h.size() == 1) CHECK(near(r.h[0], 2.0, 1e-6));
        CHECK(r.stats.evaluations > 0);
        CHECK(verify_certificate(r));
        CHECK(r.stats.certificate_valid);
        CHECK(r.tokens.size() == 1);
        if (r.tokens.size() == 1) {
            CHECK(r.tokens[0].converged);
            CHECK(r.tokens[0].status == Status::Converged);
        }
    }

    // Slowly contracting scalar map: Anderson reaches the fixed point within a
    // budget where damped Picard does not (honest matched comparison).
    const Result slow_ba = solve_scalar(op_slow, nullptr, 0.0, cfg_for(Mode::Banach, 64));
    const Result slow_an = solve_scalar(op_slow, nullptr, 0.0, cfg_for(Mode::Anderson, 64));
    print_row("slow-contract", Mode::Banach, slow_ba);
    print_row("slow-contract", Mode::Anderson, slow_an);
    CHECK(!status_ok(slow_ba.status));
    CHECK(status_ok(slow_an.status));
    CHECK(slow_an.stats.evaluations < slow_ba.stats.evaluations);

    // Fixed-count control spends exactly the configured budget.
    const Result fc = solve_scalar(op_contract, nullptr, 0.0, cfg_for(Mode::FixedCount, 7));
    print_row("contract", Mode::FixedCount, fc);
    CHECK(fc.stats.iterations == 7);
    CHECK(fc.stats.evaluations == 8); // initial evaluation + 7 updates
    CHECK(fc.h.size() == 1);
    if (fc.h.size() == 1) CHECK(near(fc.h[0], 2.0, 2e-2));

    // min_iters is a floor on early exit, not a target.
    Config c = cfg_for(Mode::Banach, 32, 0.05);
    c.min_iters = 5;
    const Result f = solve_scalar(op_fast, nullptr, 1.0, c);
    CHECK(status_ok(f.status));
    CHECK(f.stats.iterations >= 5);
}

void test_ill_conditioned() {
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
    const Result ba = solve_vector(p, h0, cfg_for(Mode::Banach, 64));
    const Result an = solve_vector(p, h0, cfg_for(Mode::Anderson, 64));
    print_row("ill-conditioned", Mode::Banach, ba);
    print_row("ill-conditioned", Mode::Anderson, an);
    CHECK(!status_ok(ba.status)); // 0.999^64 is still far from the fixed point
    CHECK(status_ok(an.status));
    CHECK(an.stats.evaluations < ba.stats.evaluations);
    CHECK(an.stats.fallback_count >= 0);
    CHECK(verify_certificate(an));
    if (an.h.size() == 2) {
        CHECK(near(an.h[0], 1000.0, 1e-2)); // 1 / (1 - 0.999)
        CHECK(near(an.h[1], 2.0, 1e-4));    // 1 / (1 - 0.5)
    }

    // Fixed memory bounds: sanitize clamps, the strict validator refuses.
    Config mem = cfg_for(Mode::Anderson);
    mem.anderson_memory = 100;
    CHECK(!config_valid(mem));
    CHECK(sanitize_config(mem).anderson_memory == kMaxAndersonMemory);
    mem.anderson_memory = 1;
    CHECK(!config_valid(mem));
    CHECK(sanitize_config(mem).anderson_memory == kMinAndersonMemory);
    const Result clamped = solve_vector(p, h0, sanitize_config(mem));
    CHECK(clamped.config.anderson_memory == kMinAndersonMemory);
}

void test_budget_curve() {
    // Same ill-conditioned map, growing evaluation budget: damped Picard decays
    // slowly (0.999^k) while Anderson reaches the fixed point early. Printed as
    // an honest residual-vs-budget comparison; monotonicity is asserted.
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
    const int32_t budgets[5] = {4, 8, 16, 32, 64};
    double prev_ba = std::numeric_limits<double>::infinity();
    double prev_an = std::numeric_limits<double>::infinity();
    for (int32_t budget : budgets) {
        const Result ba = solve_vector(p, h0, cfg_for(Mode::Banach, budget));
        const Result an = solve_vector(p, h0, cfg_for(Mode::Anderson, budget));
        std::printf("  budget=% -3d banach res=%.3e evals=%-3lld | anderson res=%.3e evals=%-3lld\n",
                    budget, ba.stats.final_residual,
                    static_cast<long long>(ba.stats.evaluations),
                    an.stats.final_residual,
                    static_cast<long long>(an.stats.evaluations));
        CHECK(ba.stats.final_residual <= prev_ba + 1e-15);
        CHECK(an.stats.final_residual <= prev_an + 1e-15);
        prev_ba = ba.stats.final_residual;
        prev_an = an.stats.final_residual;
    }
    const Result ba64 = solve_vector(p, h0, cfg_for(Mode::Banach, 64));
    const Result an32 = solve_vector(p, h0, cfg_for(Mode::Anderson, 32));
    CHECK(ba64.stats.final_residual > 0.1);   // still far after 64 Picard steps
    CHECK(an32.stats.final_residual < 1e-9);  // Anderson already exact
    CHECK(an32.stats.evaluations < ba64.stats.evaluations);
}

void test_rotation() {
    const double th = 2.0 * kPi / 3.0;
    LinearCtx c;
    c.dim = 2;
    c.a[0][0] = std::cos(th);
    c.a[0][1] = -std::sin(th);
    c.a[1][0] = std::sin(th);
    c.a[1][1] = std::cos(th);
    Problem p;
    p.dim = 2;
    p.eval = eval_linear;
    p.ctx = &c;
    const double h0[2] = {1.0, 0.0};
    const Mode modes[] = {Mode::Banach, Mode::Anderson, Mode::Nesterov, Mode::HeunRk2,
                          Mode::Rk4Dopri};
    for (Mode m : modes) {
        const Result r = solve_vector(p, h0, cfg_for(m, 64));
        print_row("rotation", m, r);
        // Honesty: a Converged status must be backed by a small residual.
        if (status_ok(r.status)) {
            CHECK(r.stats.final_residual <= 1e-8);
        }
        CHECK(verify_certificate(r));
        CHECK(r.stats.final_residual <= r.stats.initial_residual + 1e-12);
    }
    // Damped Picard on a pure rotation cannot converge; it must not claim so.
    const Result ba = solve_vector(p, h0, cfg_for(Mode::Banach, 64));
    CHECK(!status_ok(ba.status));
    CHECK(ba.status == Status::Stalled);
    CHECK(ba.stats.initial_residual > 0.0);
    CHECK(near(ba.stats.final_residual, ba.stats.best_residual, 1e-15));
}

void test_divergence() {
    const Mode modes[] = {Mode::Banach, Mode::Anderson, Mode::Nesterov, Mode::Rk4Dopri};
    for (Mode m : modes) {
        const Result r = solve_scalar(op_diverge, nullptr, 0.0, cfg_for(m, 64));
        print_row("diverge", m, r);
        CHECK(!r.h.empty());
        if (!r.h.empty()) CHECK(std::isfinite(r.h[0]));
        CHECK(verify_certificate(r));
        // Honest: Anderson can land exactly on the unstable fixed point h*=-1;
        // that is a real fixed point, not a stability guarantee. Any other mode
        // must not claim success, and success must be backed by a small residual.
        if (status_ok(r.status)) {
            CHECK(r.stats.final_residual <= 1e-8);
        } else {
            CHECK(r.stats.final_residual <= r.stats.initial_residual + 1e-12);
        }
    }
    const Result ba = solve_scalar(op_diverge, nullptr, 0.0, cfg_for(Mode::Banach, 64));
    CHECK(ba.status == Status::Diverged);
}

void test_nonlinear() {
    Problem p;
    p.dim = 2;
    p.eval = eval_nonlinear;
    p.ctx = nullptr;
    const double h0[2] = {0.3, -0.2};
    const Mode modes[] = {Mode::Anderson, Mode::Banach, Mode::Nesterov, Mode::HeunRk2,
                          Mode::Rk4Dopri};
    std::vector<std::vector<double>> fixed;
    for (Mode m : modes) {
        const Result r = solve_vector(p, h0, cfg_for(m, 512));
        print_row("nonlinear-coupled", m, r);
        CHECK_MSG(status_ok(r.status), mode_name(m));
        CHECK(residual_of_nonlinear(r.h) <= 1e-7);
        CHECK(verify_certificate(r));
        fixed.push_back(r.h);
    }
    // All converged modes must agree on the (unique, contractive) fixed point.
    for (size_t i = 1; i < fixed.size(); ++i) {
        CHECK(fixed[i].size() == fixed[0].size());
        if (fixed[i].size() == fixed[0].size()) {
            for (size_t j = 0; j < fixed[i].size(); ++j) {
                CHECK_MSG(near(fixed[i][j], fixed[0][j], 1e-5), mode_name(modes[i]));
            }
        }
    }
}

void test_per_token() {
    Problem p;
    p.dim = 6;
    p.eval = eval_token;
    p.ctx = nullptr;
    const int32_t token_map[6] = {0, 0, 1, 1, 2, 2};
    p.token_of_element = token_map;
    p.n_tokens = 3;
    const double h0[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    const Result r = solve_vector(p, h0, cfg_for(Mode::Banach, 160));
    print_row("per-token", Mode::Banach, r);
    CHECK(status_ok(r.status));
    CHECK(r.tokens.size() == 3);
    if (r.tokens.size() == 3) {
        CHECK(r.tokens[0].iterations < r.tokens[1].iterations);
        CHECK(r.tokens[1].iterations < r.tokens[2].iterations);
        CHECK(r.tokens[0].converged);
        CHECK(r.tokens[2].converged);
        for (int32_t t = 0; t < 3; ++t) {
            CHECK(r.tokens[static_cast<size_t>(t)].first_element == 2 * t);
            CHECK(r.tokens[static_cast<size_t>(t)].elements == 2);
        }
    }
    CHECK(r.stats.token_early_exits == 3);
    for (int32_t t = 0; t < 3; ++t) {
        CHECK(near(r.h[static_cast<size_t>(2 * t)], static_cast<double>(t + 1), 1e-5));
    }

    // per_token_halt=false collapses the certificate to one global token.
    Config c = cfg_for(Mode::Banach, 160);
    c.per_token_halt = false;
    const Result g = solve_vector(p, h0, c);
    CHECK(status_ok(g.status));
    CHECK(g.tokens.size() == 1);

    // An out-of-range token map fails closed before any evaluation.
    const int32_t bad_map[6] = {0, 0, 1, 1, 3, 3};
    Problem pb = p;
    pb.token_of_element = bad_map;
    pb.n_tokens = 3;
    const Result bad_a = solve_vector(pb, h0, cfg_for(Mode::Banach));
    const Result bad_b = solve_vector(pb, h0, cfg_for(Mode::Banach));
    CHECK(bad_a.status == Status::NoDataInvalidConfig);
    CHECK(bad_a.certificate_sha256 == bad_b.certificate_sha256); // deterministic failure

    // Non-contiguous token blocks are refused (token = contiguous range).
    const int32_t noncontig[3] = {0, 1, 0};
    Problem pn;
    pn.dim = 3;
    pn.eval = eval_token;
    pn.token_of_element = noncontig;
    pn.n_tokens = 2;
    const double h3[3] = {0.0, 0.0, 0.0};
    CHECK(solve_vector(pn, h3, cfg_for(Mode::Banach)).status ==
          Status::NoDataInvalidConfig);
}

void test_anderson_guard() {
    // F(h) = h + 1 has a constant residual, so every residual difference is
    // zero: the least-squares matrix is singular and the solver must fall back
    // to a Banach step instead of trusting an undefined gamma.
    Config c = cfg_for(Mode::Anderson, 16);
    c.anderson_regularization = 0.0;
    const Result r = solve_scalar([](double h, void *) { return h + 1.0; }, nullptr, 0.0, c);
    print_row("no-fixed-point", Mode::Anderson, r);
    CHECK(r.stats.fallback_count > 0);
    CHECK(!status_ok(r.status));
    CHECK(verify_certificate(r));
    CHECK(r.stats.final_residual <= r.stats.initial_residual + 1e-12);

    // A tiny trust region forces the step guard even on a well-behaved map.
    Config t = cfg_for(Mode::Anderson, 16);
    t.trust_region = 1e-6;
    const Result g = solve_scalar(op_contract, nullptr, 0.0, t);
    CHECK(g.stats.fallback_count > 0);
    CHECK(verify_certificate(g));
}

void test_determinism_tamper() {
    Problem p;
    p.dim = 2;
    p.eval = eval_nonlinear;
    const double h0[2] = {0.1, 0.2};
    const Config c = cfg_for(Mode::Anderson, 64);
    const Result a = solve_vector(p, h0, c);
    const Result b = solve_vector(p, h0, c);
    CHECK(a.status == b.status);
    CHECK(same_bits(a.h, b.h));
    CHECK(a.stats.evaluations == b.stats.evaluations);
    CHECK(a.stats.iterations == b.stats.iterations);
    CHECK(a.stats.fallback_count == b.stats.fallback_count);
    CHECK(a.certificate_sha256 == b.certificate_sha256);
    CHECK(a.certificate_sha256.size() == 64);
    CHECK(verify_certificate(a));

    // The adaptive ODE path is deterministic too.
    const Config oc = cfg_for(Mode::Rk4Dopri, 32);
    const Result oa = solve_vector(p, h0, oc);
    const Result ob = solve_vector(p, h0, oc);
    CHECK(oa.certificate_sha256 == ob.certificate_sha256);
    CHECK(same_bits(oa.h, ob.h));
    CHECK(verify_certificate(oa));

    Result t = a;
    t.stats.evaluations += 1;
    CHECK(!verify_certificate(t));
    t = a;
    t.stats.final_residual += 1e-6;
    CHECK(!verify_certificate(t));
    t = a;
    if (!t.h.empty()) t.h[0] += 1e-3;
    CHECK(!verify_certificate(t));
    t = a;
    if (!t.tokens.empty()) t.tokens[0].iterations += 1;
    CHECK(!verify_certificate(t));
    t = a;
    t.status = Status::Diverged;
    CHECK(!verify_certificate(t));
    t = a;
    t.certificate_sha256[0] = (t.certificate_sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_certificate(t));
    t = a;
    t.certificate_sha256.clear();
    CHECK(!verify_certificate(t));
}

void test_guards() {
    LinearCtx c;
    Problem p;
    p.dim = 2;
    p.eval = eval_linear;
    p.ctx = &c;
    const double h0[2] = {0.0, 0.0};
    const Config good = cfg_for(Mode::Anderson);

    Problem e;
    e.dim = 0;
    e.eval = eval_linear;
    e.ctx = &c;
    CHECK(solve_vector(e, h0, good).status == Status::NoDataEmpty);
    Problem e2 = p;
    e2.eval = nullptr;
    CHECK(solve_vector(e2, h0, good).status == Status::NoDataEmpty);
    CHECK(solve_vector(p, nullptr, good).status == Status::NoDataEmpty);

    Config bad = good;
    bad.max_iters = 0;
    CHECK(solve_vector(p, h0, bad).status == Status::NoDataInvalidConfig);
    bad = good;
    bad.tol = std::numeric_limits<double>::quiet_NaN();
    CHECK(solve_vector(p, h0, bad).status == Status::NoDataInvalidConfig);
    bad = good;
    bad.damping = 2.0;
    CHECK(solve_vector(p, h0, bad).status == Status::NoDataInvalidConfig);
    CHECK(std::string(config_reason(bad)) == "NODATA:damping-out-of-range");

    const double hn[2] = {0.0, std::numeric_limits<double>::infinity()};
    CHECK(solve_vector(p, hn, good).status == Status::NoDataNonFinite);

    Problem pn = p;
    pn.eval = eval_nan_operator;
    CHECK(solve_vector(pn, h0, good).status == Status::NoDataNonFinite);
    Problem pe = p;
    pe.eval = eval_operator_error;
    CHECK(solve_vector(pe, h0, good).status == Status::NoDataOperatorError);

    // Null scalar operator fails closed.
    CHECK(solve_scalar(nullptr, nullptr, 0.0, good).status == Status::NoDataEmpty);

    // Non-finite scalar operator output is typed NODATA, not a pass.
    CHECK(solve_scalar(op_bad, nullptr, 0.0, good).status == Status::NoDataNonFinite);

    // Every failure receipt is still canonical and verifiable.
    const Result fail = solve_vector(pe, h0, good);
    CHECK(verify_certificate(fail));
    CHECK(std::isnan(fail.stats.final_residual)); // no numeric claim is fabricated
}

void test_wiring() {
    WiringSuggestion w = suggest_wiring(Mode::Banach, 4);
    CHECK(w.loop_mode == SuggestedLoopMode::AnchoredBanachCore);
    CHECK(w.core_evaluations_per_step == 1);
    CHECK(!w.requires_graph_change);
    CHECK(w.passes == 4);

    w = suggest_wiring(Mode::HeunRk2, 4);
    CHECK(w.loop_mode == SuggestedLoopMode::HeunRk2Midpoint);
    CHECK(w.core_evaluations_per_step == 2);
    CHECK(!w.requires_graph_change);

    w = suggest_wiring(Mode::Rk4Dopri, 100);
    CHECK(w.loop_mode == SuggestedLoopMode::FutureImplicit);
    CHECK(w.core_evaluations_per_step == 6);
    CHECK(w.requires_graph_change);
    CHECK(w.passes == 8);

    w = suggest_wiring(Mode::Anderson, 0);
    CHECK(w.loop_mode == SuggestedLoopMode::FutureImplicit);
    CHECK(w.passes == 1);
}

} // namespace

int main() {
    std::printf("implicit_loop_solver unit test (synthetic operators only)\n");
    test_meta();
    test_sha256();
    test_scalar_contraction();
    test_ill_conditioned();
    test_budget_curve();
    test_rotation();
    test_divergence();
    test_nonlinear();
    test_per_token();
    test_anderson_guard();
    test_determinism_tamper();
    test_guards();
    test_wiring();
    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
