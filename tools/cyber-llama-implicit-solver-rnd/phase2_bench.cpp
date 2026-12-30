// Phase-2 implicit solver R&D benchmark driver (synthetic fixtures only).
// Pre-registered families/seeds/controls; deterministic seeds; equal eval
// budgets; strict receipt/certificate checks. Classical CPU only.
//
// Usage: phase2_bench <out.json>

#include "cyber_llama/implicit_loop_solver.hpp"
#include "cyber_llama/implicit_loop_solver_phase2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace cyber_llama;
using namespace cyber_llama::implicit_loop_p2;
using implicit_loop::Problem;
using implicit_loop::Status;
using implicit_loop::status_ok;
using implicit_loop::status_reason;

namespace {

const double kPi = 3.14159265358979323846;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double u01() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double sym() { return 2.0 * u01() - 1.0; }
};

double vnorm(const std::vector<double> & v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

double vrms_diff(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(a.size()));
}

double vdot(const std::vector<double> & a, const std::vector<double> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

enum class Fam {
    Contraction = 0,
    Stiff = 1,
    Rotational = 2,
    IllConditioned = 3,
    Associative = 4,
    Trivial = 5,
    Divergent = 6,
};

const char * fam_name(Fam f) {
    switch (f) {
        case Fam::Contraction: return "contraction";
        case Fam::Stiff: return "stiff";
        case Fam::Rotational: return "rotational";
        case Fam::IllConditioned: return "ill_conditioned";
        case Fam::Associative: return "associative";
        case Fam::Trivial: return "trivial";
        case Fam::Divergent: return "divergent";
    }
    return "unknown";
}

struct Task {
    std::string id;
    std::string family;
    std::string split;
    int split_id = 0;
    int instance = 0;
    uint32_t seed = 0;
    int32_t dim = 0;
    int32_t kind = 0; // 0 linear planted, 1 no-fixed-point F=h+1
    std::vector<double> A;
    std::vector<double> b;
    std::vector<double> hstar;
    std::vector<double> h0;
    bool has_oracle = false;
    bool oracle_unstable = false;
    bool no_fixed_point = false;
    std::string oracle_kind;
    double oracle_residual_at_hstar = 0.0;
};

std::vector<double> make_orthogonal(int32_t dim, Rng & rng) {
    std::vector<double> U(static_cast<size_t>(dim) * dim, 0.0);
    for (int32_t i = 0; i < dim; ++i) U[static_cast<size_t>(i) * dim + i] = 1.0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int32_t k = 0; k + 1 < dim; ++k) {
            const double th = 0.31 + 0.57 * static_cast<double>(k + dim * pass) + 1.3 * rng.sym();
            const double c = std::cos(th);
            const double s = std::sin(th);
            for (int32_t j = 0; j < dim; ++j) {
                const size_t a = static_cast<size_t>(k) * dim + j;
                const size_t bidx = static_cast<size_t>(k + 1) * dim + j;
                const double va = U[a];
                const double vb = U[bidx];
                U[a] = c * va - s * vb;
                U[bidx] = s * va + c * vb;
            }
        }
    }
    return U;
}

std::vector<double> linear_A_from_spectrum(int32_t dim, const std::vector<double> & lam,
                                           const std::vector<double> & U) {
    std::vector<double> A(static_cast<size_t>(dim) * dim, 0.0);
    for (int32_t i = 0; i < dim; ++i) {
        for (int32_t j = 0; j < dim; ++j) {
            double acc = 0.0;
            for (int32_t k = 0; k < dim; ++k) {
                acc += U[static_cast<size_t>(i) * dim + k] * lam[static_cast<size_t>(k)] *
                       U[static_cast<size_t>(j) * dim + k];
            }
            A[static_cast<size_t>(i) * dim + j] = acc;
        }
    }
    return A;
}

void plant_b(Task & t) {
    t.b.assign(static_cast<size_t>(t.dim), 0.0);
    for (int32_t i = 0; i < t.dim; ++i) {
        double acc = 0.0;
        for (int32_t j = 0; j < t.dim; ++j) {
            acc += t.A[static_cast<size_t>(i) * t.dim + j] * t.hstar[static_cast<size_t>(j)];
        }
        t.b[static_cast<size_t>(i)] = t.hstar[static_cast<size_t>(i)] - acc;
    }
}

int32_t eval_task(const double * h, double * out, int32_t dim, void * ctx) {
    const Task * t = static_cast<const Task *>(ctx);
    if (t == nullptr || dim != t->dim) return -1;
    if (t->kind == 1) {
        for (int32_t i = 0; i < dim; ++i) out[i] = h[i] + 1.0;
        return 0;
    }
    for (int32_t i = 0; i < dim; ++i) {
        double acc = t->b[static_cast<size_t>(i)];
        for (int32_t j = 0; j < dim; ++j) {
            acc += t->A[static_cast<size_t>(i) * dim + j] * h[static_cast<size_t>(j)];
        }
        out[static_cast<size_t>(i)] = acc;
    }
    return 0;
}

double residual_of_task(const Task & t, const std::vector<double> & h) {
    if (static_cast<int32_t>(h.size()) != t.dim) return std::numeric_limits<double>::quiet_NaN();
    std::vector<double> out(static_cast<size_t>(t.dim), 0.0);
    if (eval_task(h.data(), out.data(), t.dim, const_cast<Task *>(&t)) != 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return vrms_diff(out, h);
}

Task build_task(Fam fam, const std::string & split, int split_id, int instance, int seed_base) {
    Task t;
    t.family = fam_name(fam);
    t.split = split;
    t.split_id = split_id;
    t.instance = instance;
    t.seed = static_cast<uint32_t>(seed_base + static_cast<int>(fam) * 100 + instance);
    t.id = std::string(fam_name(fam)) + "_" + split + "_" + std::to_string(instance) + "_s" +
           std::to_string(t.seed);
    Rng rng(static_cast<uint64_t>(t.seed) * 0x9e3779b97f4a7c15ULL + 7);
    const int32_t fam_idx = static_cast<int32_t>(fam);

    if (fam == Fam::Contraction) {
        t.dim = 4;
        std::vector<double> lam(4);
        for (int32_t k = 0; k < 4; ++k) lam[static_cast<size_t>(k)] = 0.25 + 0.60 * rng.u01();
        const std::vector<double> U = make_orthogonal(t.dim, rng);
        t.A = linear_A_from_spectrum(t.dim, lam, U);
        t.hstar.resize(t.dim);
        for (int32_t i = 0; i < t.dim; ++i) t.hstar[i] = rng.sym();
        if (vnorm(t.hstar) < 0.25) t.hstar[0] += 1.0;
        plant_b(t);
        t.h0.assign(t.dim, 0.0);
        t.has_oracle = true;
        t.oracle_kind = "analytic-fixed-point";
    } else if (fam == Fam::Stiff) {
        t.dim = 4;
        std::vector<double> lam(4);
        lam[0] = 0.985 + 0.010 * rng.u01();
        lam[1] = 0.955 + 0.020 * rng.u01();
        lam[2] = 0.910 + 0.030 * rng.u01();
        lam[3] = 0.840 + 0.050 * rng.u01();
        const std::vector<double> U = make_orthogonal(t.dim, rng);
        t.A = linear_A_from_spectrum(t.dim, lam, U);
        t.hstar.resize(t.dim);
        for (int32_t i = 0; i < t.dim; ++i) t.hstar[i] = rng.sym();
        if (vnorm(t.hstar) < 0.25) t.hstar[0] += 1.0;
        plant_b(t);
        t.h0.assign(t.dim, 0.0);
        t.has_oracle = true;
        t.oracle_kind = "analytic-fixed-point";
    } else if (fam == Fam::Rotational) {
        t.dim = 2;
        const double rho = 0.97 + 0.03 * rng.u01();
        const double th = kPi * (0.55 + 0.35 * rng.u01());
        const double c = std::cos(th);
        const double s = std::sin(th);
        t.A = {rho * c, -rho * s, rho * s, rho * c};
        t.hstar.resize(2);
        for (int32_t i = 0; i < 2; ++i) t.hstar[i] = rng.sym();
        if (vnorm(t.hstar) < 0.25) t.hstar[0] += 1.0;
        plant_b(t);
        t.h0.resize(2);
        for (int32_t i = 0; i < 2; ++i) t.h0[i] = rng.sym();
        if (vrms_diff(t.h0, t.hstar) < 0.25) t.h0[0] += 0.75;
        t.has_oracle = true;
        t.oracle_kind = "analytic-fixed-point";
    } else if (fam == Fam::IllConditioned) {
        t.dim = 4;
        std::vector<double> lam(4);
        lam[0] = 0.999;
        lam[1] = 0.45 + 0.10 * rng.u01();
        lam[2] = 0.15 + 0.10 * rng.u01();
        lam[3] = 0.02 + 0.03 * rng.u01();
        const std::vector<double> U = make_orthogonal(t.dim, rng);
        t.A = linear_A_from_spectrum(t.dim, lam, U);
        t.hstar.resize(t.dim);
        for (int32_t i = 0; i < t.dim; ++i) t.hstar[i] = rng.sym();
        if (vnorm(t.hstar) < 0.25) t.hstar[0] += 1.0;
        plant_b(t);
        t.h0.assign(t.dim, 0.0);
        t.has_oracle = true;
        t.oracle_kind = "analytic-fixed-point";
    } else if (fam == Fam::Associative) {
        t.dim = 8;
        std::vector<double> p(8);
        for (int32_t i = 0; i < 8; ++i) p[static_cast<size_t>(i)] = rng.sym();
        const double pn = vnorm(p);
        if (pn < 0.25) p[0] += 1.0;
        const double pn2 = std::max(1e-12, vdot(p, p));
        const std::vector<double> U = make_orthogonal(8, rng);
        t.A.assign(64, 0.0);
        for (int32_t i = 0; i < 8; ++i) {
            for (int32_t j = 0; j < 8; ++j) {
                t.A[static_cast<size_t>(i) * 8 + j] =
                    ((i == j) ? 0.50 : 0.0) + 0.35 * p[static_cast<size_t>(i)] *
                                                  p[static_cast<size_t>(j)] / pn2 +
                    0.08 * U[static_cast<size_t>(i) * 8 + j];
            }
        }
        t.hstar.resize(8);
        for (int32_t i = 0; i < 8; ++i) t.hstar[i] = rng.sym();
        plant_b(t);
        t.h0.assign(8, 0.0);
        t.has_oracle = true;
        t.oracle_kind = "analytic-fixed-point";
    } else if (fam == Fam::Trivial) {
        t.dim = 2;
        t.A.assign(4, 0.0);
        t.hstar.resize(2);
        for (int32_t i = 0; i < 2; ++i) t.hstar[i] = rng.sym() + (i == 0 ? 0.5 : 0.0);
        plant_b(t);
        t.h0.assign(2, 0.0);
        if ((instance % 2) == 0) t.h0 = t.hstar;
        t.has_oracle = true;
        t.oracle_kind = "analytic-fixed-point";
    } else { // Divergent
        t.dim = 2;
        if (instance == 4) {
            t.kind = 1;
            t.A.assign(4, 0.0);
            t.b.assign(2, 0.0);
            t.h0.assign(2, 0.0);
            t.no_fixed_point = true;
            t.has_oracle = false;
            t.oracle_kind = "NODATA:no-fixed-point";
        } else {
            std::vector<double> lam(2);
            lam[0] = 1.5 + 0.4 * rng.u01();
            lam[1] = 1.2 + 0.4 * rng.u01();
            const std::vector<double> U = make_orthogonal(t.dim, rng);
            t.A = linear_A_from_spectrum(t.dim, lam, U);
            t.hstar.resize(2);
            for (int32_t i = 0; i < 2; ++i) t.hstar[i] = rng.sym();
            plant_b(t);
            t.h0.resize(2);
            for (int32_t i = 0; i < 2; ++i) t.h0[i] = t.hstar[static_cast<size_t>(i)] + 0.6 * rng.sym();
            if (vrms_diff(t.h0, t.hstar) < 0.2) t.h0[0] += 0.6;
            t.has_oracle = true;
            t.oracle_unstable = true;
            t.oracle_kind = "analytic-unstable-fixed-point";
        }
    }
    (void)fam_idx;
    if (t.has_oracle) t.oracle_residual_at_hstar = residual_of_task(t, t.hstar);
    return t;
}

struct MethodSpec {
    Mode mode;
    const char * label;
    const char * role;
};

const MethodSpec kMethods[] = {
    {Mode::Banach, "banach", "control_naive_picard"},
    {Mode::FixedCount, "fixed-count", "control_equal_eval_budget"},
    {Mode::HeunRk2, "heun-rk2", "control_midpoint_rk2"},
    {Mode::Anderson, "anderson", "baseline_accel_r308"},
    {Mode::Nesterov, "nesterov", "baseline_momentum_r308"},
    {Mode::Rk4Dopri, "rk4-dopri", "baseline_ode_dopri5"},
    {Mode::ZeroControl, "zero-control", "negative_no_update"},
    {Mode::RandomControl, "random-control", "negative_deterministic_random"},
    {Mode::HybridAdaptive, "hybrid-adaptive", "variant_hybrid_controller"},
    {Mode::RestartedAnderson, "restarted-anderson", "variant_restarted_anderson"},
    {Mode::AdaptiveNesterov, "adaptive-nesterov", "variant_adaptive_relaxation"},
    {Mode::ScheduledAnderson, "scheduled-anderson", "variant_reg_memory_schedule"},
    {Mode::DopriAnderson, "dopri-anderson", "variant_mixed_dopri_anderson"},
    {Mode::Rk23, "rk23-bs", "variant_cheap_ode_subset"},
    {Mode::DopriTolSchedule, "dopri-tol-schedule", "variant_tolerance_schedule"},
};

struct Row {
    int split_id = 0;
    std::string split;
    std::string family;
    std::string task_id;
    uint32_t seed = 0;
    int instance = 0;
    int32_t budget = 0;
    std::string method;
    std::string role;
    std::string status;
    bool converged = false;
    bool success = false;
    int64_t evals = 0;
    int64_t work_units = 0;
    int32_t iterations = 0;
    int32_t accepted = 0;
    int32_t rejected = 0;
    int32_t rollbacks = 0;
    int32_t fallbacks = 0;
    int32_t restarts = 0;
    int32_t switches = 0;
    int32_t ode_attempts = 0;
    int32_t ode_rejects = 0;
    double initial_residual = 0.0;
    double final_residual = 0.0;
    double best_residual = 0.0;
    double verified_residual = 0.0;
    bool has_oracle_error = false;
    double oracle_error = 0.0;
    bool oracle_unstable = false;
    bool near_unstable_oracle = false;
    bool rolled_back = false;
    bool budget_exhausted = false;
    bool certificate_valid = false;
    std::string certificate_sha256;
    double latency_ns_median = 0.0;
};

Config make_cfg(Mode m, int32_t budget, double tol, uint32_t seed) {
    Config c = default_config(m);
    c.max_iters = (m == Mode::FixedCount) ? std::max<int32_t>(1, budget - 1) : budget;
    c.eval_budget = budget;
    c.work_budget = 0; // auto deterministic (documented formula)
    c.tol = tol;
    c.rtol = 1e-9;
    c.atol = 1e-12;
    c.seed = seed;
    return c;
}

Row run_row(const Task & task, const MethodSpec & ms, int32_t budget, double tol,
            int repeats, bool timing) {
    const Config cfg = make_cfg(ms.mode, budget, tol, task.seed);
    Problem p;
    p.dim = task.dim;
    p.eval = eval_task;
    p.ctx = const_cast<Task *>(&task);
    const Result res = solve_vector(p, task.h0.data(), cfg);
    Row row;
    row.split_id = task.split_id;
    row.split = task.split;
    row.family = task.family;
    row.task_id = task.id;
    row.seed = task.seed;
    row.instance = task.instance;
    row.budget = budget;
    row.method = ms.label;
    row.role = ms.role;
    row.status = status_reason(res.status);
    row.converged = status_ok(res.status);
    row.evals = res.stats.evaluations;
    row.work_units = res.stats.work_units;
    row.iterations = res.stats.iterations;
    row.accepted = res.stats.accepted_steps;
    row.rejected = res.stats.rejected_steps;
    row.rollbacks = res.stats.rollbacks;
    row.fallbacks = res.stats.fallbacks;
    row.restarts = res.stats.restarts;
    row.switches = res.stats.controller_switches;
    row.ode_attempts = res.stats.ode_attempts;
    row.ode_rejects = res.stats.ode_rejects;
    row.initial_residual = res.stats.initial_residual;
    row.final_residual = res.stats.final_residual;
    row.best_residual = res.stats.best_residual;
    row.verified_residual = residual_of_task(task, res.h);
    row.has_oracle_error = task.has_oracle;
    if (task.has_oracle) row.oracle_error = vrms_diff(res.h, task.hstar);
    row.oracle_unstable = task.oracle_unstable;
    row.near_unstable_oracle = task.oracle_unstable && task.has_oracle && row.oracle_error <= 1e-6;
    row.rolled_back = res.rolled_back;
    row.budget_exhausted = res.stats.budget_exhausted;
    row.certificate_valid = verify_certificate(res) && res.stats.certificate_valid;
    row.certificate_sha256 = res.certificate_sha256;

    const bool finite_res = std::isfinite(row.verified_residual);
    if (task.no_fixed_point) {
        row.success = !row.converged && finite_res;
    } else if (task.oracle_unstable) {
        row.success = !row.converged && finite_res &&
                      row.best_residual <= row.initial_residual + 1e-12;
    } else {
        row.success = row.converged && finite_res && row.verified_residual <= tol * 2.0 + 1e-15 &&
                      row.certificate_valid;
    }

    if (timing && repeats > 0) {
        std::vector<double> times;
        times.reserve(static_cast<size_t>(repeats));
        constexpr int kBatch = 8;
        for (int r = 0; r < repeats; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int b = 0; b < kBatch; ++b) {
                const Result rr = solve_vector(p, task.h0.data(), cfg);
                (void)rr;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ns =
                static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) /
                static_cast<double>(kBatch);
            times.push_back(ns);
        }
        std::sort(times.begin(), times.end());
        row.latency_ns_median = times[times.size() / 2];
    }
    return row;
}

std::string num(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os << std::setprecision(17) << v;
    return os.str();
}

std::string jstr(const std::string & s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += c;
        } else if (c == '\n') {
            o += "\\n";
        } else {
            o += c;
        }
    }
    o += '"';
    return o;
}

std::string bstr(bool b) { return b ? "true" : "false"; }

void append_det(std::ostringstream & det, const Row & r) {
    det << r.split_id << '|' << r.split << '|' << r.family << '|' << r.task_id << '|'
        << r.seed << '|' << r.instance << '|' << r.budget << '|' << r.method << '|' << r.role
        << '|' << r.status << '|' << (r.converged ? 1 : 0) << '|' << (r.success ? 1 : 0) << '|'
        << r.evals << '|' << r.work_units << '|' << r.iterations << '|' << r.accepted << '|'
        << r.rejected << '|' << r.rollbacks << '|' << r.fallbacks << '|' << r.restarts << '|'
        << r.switches << '|' << r.ode_attempts << '|' << r.ode_rejects << '|'
        << num(r.initial_residual) << '|' << num(r.final_residual) << '|'
        << num(r.best_residual) << '|' << num(r.verified_residual) << '|'
        << (r.has_oracle_error ? num(r.oracle_error) : std::string("null")) << '|'
        << (r.oracle_unstable ? 1 : 0) << '|' << (r.near_unstable_oracle ? 1 : 0) << '|'
        << (r.rolled_back ? 1 : 0) << '|' << (r.budget_exhausted ? 1 : 0) << '|'
        << (r.certificate_valid ? 1 : 0) << '|' << r.certificate_sha256 << '\n';
}

void emit_row(std::ostringstream & os, const Row & r) {
    os << "{\"split\":" << jstr(r.split) << ",\"family\":" << jstr(r.family)
       << ",\"task_id\":" << jstr(r.task_id) << ",\"seed\":" << r.seed
       << ",\"instance\":" << r.instance << ",\"budget\":" << r.budget
       << ",\"method\":" << jstr(r.method) << ",\"role\":" << jstr(r.role)
       << ",\"status\":" << jstr(r.status) << ",\"converged\":" << bstr(r.converged)
       << ",\"task_success\":" << bstr(r.success) << ",\"evals\":" << r.evals
       << ",\"work_units\":" << r.work_units << ",\"iterations\":" << r.iterations
       << ",\"accepted\":" << r.accepted << ",\"rejected\":" << r.rejected
       << ",\"rollbacks\":" << r.rollbacks << ",\"fallbacks\":" << r.fallbacks
       << ",\"restarts\":" << r.restarts << ",\"controller_switches\":" << r.switches
       << ",\"ode_attempts\":" << r.ode_attempts << ",\"ode_rejects\":" << r.ode_rejects
       << ",\"initial_residual\":" << num(r.initial_residual)
       << ",\"final_residual\":" << num(r.final_residual)
       << ",\"best_residual\":" << num(r.best_residual)
       << ",\"verified_residual\":" << num(r.verified_residual)
       << ",\"oracle_error\":" << (r.has_oracle_error ? num(r.oracle_error) : std::string("null"))
       << ",\"oracle_unstable\":" << bstr(r.oracle_unstable)
       << ",\"near_unstable_oracle\":" << bstr(r.near_unstable_oracle)
       << ",\"rolled_back\":" << bstr(r.rolled_back)
       << ",\"budget_exhausted\":" << bstr(r.budget_exhausted)
       << ",\"certificate_valid\":" << bstr(r.certificate_valid)
       << ",\"certificate_sha256\":" << jstr(r.certificate_sha256)
       << ",\"latency_ns_median\":" << num(r.latency_ns_median) << "}";
}

} // namespace

int main(int argc, char ** argv) {
    const std::string out_path = (argc > 1) ? argv[1] : "/tmp/opencode/w13_nextgen_p2s1/bench_raw.json";
    const double kTol = 1e-8;
    const int32_t kBudgets[3] = {32, 64, 128};
    const bool kTiming = true;
    const int kRepeats = 5;

    // Pre-registered splits: dev seeds base 2000, confirm seeds base 5000.
    std::vector<Task> tasks;
    tasks.reserve(64);
    for (int split = 0; split < 2; ++split) {
        const std::string split_name = (split == 0) ? "dev" : "confirm";
        const int seed_base = (split == 0) ? 2000 : 5000;
        for (int f = 0; f < 7; ++f) {
            for (int inst = 1; inst <= 4; ++inst) {
                tasks.push_back(build_task(static_cast<Fam>(f), split_name, split, inst, seed_base));
            }
        }
    }

    std::vector<Row> rows;
    rows.reserve(tasks.size() * 3 * 15);
    std::ostringstream det;
    det << "P2S1|v1|tol=" << num(kTol) << '\n';
    for (const Task & t : tasks) {
        det << "TASK|" << t.id << '|' << t.dim << '|' << t.kind << '|'
            << t.has_oracle << '|' << t.oracle_unstable << '|' << t.no_fixed_point << '|'
            << num(t.oracle_residual_at_hstar) << '\n';
    }
    bool any_bad_cert = false;
    bool any_budget_violation = false;
    bool any_dishonest = false;
    for (const Task & t : tasks) {
        for (int bi = 0; bi < 3; ++bi) {
            const int32_t budget = kBudgets[bi];
            for (const MethodSpec & ms : kMethods) {
                Row r = run_row(t, ms, budget, kTol, kRepeats, kTiming);
                if (!r.certificate_valid) any_bad_cert = true;
                if (r.evals > budget) any_budget_violation = true;
                if (r.converged && !(r.verified_residual <= kTol * 2.0 + 1e-15)) any_dishonest = true;
                append_det(det, r);
                rows.push_back(r);
            }
        }
    }

    // Parameter independence sweep on confirm split at budget 64.
    struct ParamCfg {
        const char * label;
        double damping;
        int32_t memory;
        double relax_min;
        double stiff_ratio;
        double rotate;
    };
    const ParamCfg param_cfgs[] = {
        {"default", 1.0, 4, 0.05, 0.8, -0.2},
        {"damping0.5", 0.5, 4, 0.05, 0.8, -0.2},
        {"damping0.8", 0.8, 4, 0.05, 0.8, -0.2},
        {"memory2", 1.0, 2, 0.05, 0.8, -0.2},
        {"memory8", 1.0, 8, 0.05, 0.8, -0.2},
    };
    std::vector<Row> sweep_rows;
    for (const Task & t : tasks) {
        if (t.split != "confirm") continue;
        for (const ParamCfg & pc : param_cfgs) {
            Config cfg = make_cfg(Mode::HybridAdaptive, 64, kTol, t.seed);
            cfg.damping = pc.damping;
            cfg.anderson_memory = pc.memory;
            cfg.relax_min = pc.relax_min;
            cfg.stiff_ratio = pc.stiff_ratio;
            cfg.rotate_threshold = pc.rotate;
            Problem p;
            p.dim = t.dim;
            p.eval = eval_task;
            p.ctx = const_cast<Task *>(&t);
            const Result res = solve_vector(p, t.h0.data(), cfg);
            Row r;
            r.split_id = t.split_id;
            r.split = t.split;
            r.family = t.family;
            r.task_id = t.id;
            r.seed = t.seed;
            r.instance = t.instance;
            r.budget = 64;
            r.method = std::string("hybrid-adaptive[") + pc.label + "]";
            r.role = "parameter_independence_sweep";
            r.status = status_reason(res.status);
            r.converged = status_ok(res.status);
            r.evals = res.stats.evaluations;
            r.work_units = res.stats.work_units;
            r.iterations = res.stats.iterations;
            r.accepted = res.stats.accepted_steps;
            r.rejected = res.stats.rejected_steps;
            r.rollbacks = res.stats.rollbacks;
            r.fallbacks = res.stats.fallbacks;
            r.restarts = res.stats.restarts;
            r.switches = res.stats.controller_switches;
            r.ode_attempts = res.stats.ode_attempts;
            r.ode_rejects = res.stats.ode_rejects;
            r.initial_residual = res.stats.initial_residual;
            r.final_residual = res.stats.final_residual;
            r.best_residual = res.stats.best_residual;
            r.verified_residual = residual_of_task(t, res.h);
            r.has_oracle_error = t.has_oracle;
            if (t.has_oracle) r.oracle_error = vrms_diff(res.h, t.hstar);
            r.oracle_unstable = t.oracle_unstable;
            r.near_unstable_oracle = t.oracle_unstable && t.has_oracle && r.oracle_error <= 1e-6;
            r.rolled_back = res.rolled_back;
            r.budget_exhausted = res.stats.budget_exhausted;
            r.certificate_valid = verify_certificate(res) && res.stats.certificate_valid;
            r.certificate_sha256 = res.certificate_sha256;
            if (t.no_fixed_point) {
                r.success = !r.converged && std::isfinite(r.verified_residual);
            } else if (t.oracle_unstable) {
                r.success = !r.converged && std::isfinite(r.verified_residual) &&
                            r.best_residual <= r.initial_residual + 1e-12;
            } else {
                r.success = r.converged && std::isfinite(r.verified_residual) &&
                            r.verified_residual <= kTol * 2.0 + 1e-15 && r.certificate_valid;
            }
            if (!r.certificate_valid) any_bad_cert = true;
            append_det(det, r);
            sweep_rows.push_back(r);
        }
    }

    const std::string digest = implicit_loop::sha256_hex(det.str());

    std::ostringstream os;
    os << "{\n";
    os << " \"schema\":\"nextgen_p2_solver_rnd_bench_raw_v1\",\n";
    os << " \"preregistration\":{"
       << "\"tol\":" << num(kTol)
       << ",\"rtol\":1e-9,\"atol\":1e-12,\"budgets\":[32,64,128]"
       << ",\"dev_seed_base\":2000,\"confirm_seed_base\":5000"
       << ",\"instances_per_family\":4,\"families\":7,\"splits\":2"
       << ",\"methods\":15,\"parameter_sweep_configs\":5"
       << ",\"latency_repeats\":" << kRepeats
       << ",\"deterministic_digest_excludes_latency\":true},\n";
    os << " \"methods\":[";
    for (size_t i = 0; i < sizeof(kMethods) / sizeof(kMethods[0]); ++i) {
        if (i) os << ',';
        os << "{\"label\":" << jstr(kMethods[i].label)
           << ",\"mode\":" << static_cast<int32_t>(kMethods[i].mode)
           << ",\"role\":" << jstr(kMethods[i].role) << "}";
    }
    os << "],\n";
    os << " \"tasks\":[";
    for (size_t i = 0; i < tasks.size(); ++i) {
        const Task & t = tasks[i];
        if (i) os << ',';
        os << "{\"id\":" << jstr(t.id) << ",\"split\":" << jstr(t.split)
           << ",\"family\":" << jstr(t.family) << ",\"seed\":" << t.seed
           << ",\"instance\":" << t.instance << ",\"dim\":" << t.dim
           << ",\"kind\":" << t.kind << ",\"has_oracle\":" << bstr(t.has_oracle)
           << ",\"oracle_unstable\":" << bstr(t.oracle_unstable)
           << ",\"no_fixed_point\":" << bstr(t.no_fixed_point)
           << ",\"oracle_kind\":" << jstr(t.oracle_kind)
           << ",\"oracle_residual_at_hstar\":" << num(t.oracle_residual_at_hstar) << "}";
    }
    os << "],\n";
    os << " \"rows\":[";
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i) os << ',';
        os << '\n';
        emit_row(os, rows[i]);
    }
    os << "\n],\n";
    os << " \"parameter_sweep\":[";
    for (size_t i = 0; i < sweep_rows.size(); ++i) {
        if (i) os << ',';
        os << '\n';
        emit_row(os, sweep_rows[i]);
    }
    os << "\n],\n";
    os << " \"deterministic_digest\":" << jstr(digest) << ",\n";
    os << " \"cutwire_checks\":{"
       << "\"all_certificates_valid\":" << bstr(!any_bad_cert)
       << ",\"no_eval_budget_violation\":" << bstr(!any_budget_violation)
       << ",\"no_dishonest_convergence\":" << bstr(!any_dishonest) << "}\n";
    os << "}\n";

    std::ofstream f(out_path);
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
        return 1;
    }
    f << os.str();
    f.close();
    std::printf("rows=%zu sweep_rows=%zu tasks=%zu digest=%s bad_cert=%d budget_violation=%d dishonest=%d\n",
                rows.size(), sweep_rows.size(), tasks.size(), digest.c_str(),
                any_bad_cert ? 1 : 0, any_budget_violation ? 1 : 0, any_dishonest ? 1 : 0);
    if (any_bad_cert || any_budget_violation || any_dishonest) return 2;
    return 0;
}
