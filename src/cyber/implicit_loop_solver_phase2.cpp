// Phase-2 deterministic implicit-depth / equilibrium loop solver R&D module.
// Classical CPU arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/implicit_loop_solver_phase2.hpp for the contract.

#include "cyber_llama/implicit_loop_solver_phase2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace implicit_loop_p2 {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kGuardImprove = 1e-3;
constexpr double kHardMaxNorm = 1e12;
constexpr double kPivotFloor = 1e-14;
constexpr int32_t kModeMin = 0;
constexpr int32_t kModeMax = 14;

bool finite(double v) noexcept { return std::isfinite(v); }

double clamp_finite(double v, double lo, double hi, double fallback) noexcept {
    if (!finite(v)) return fallback;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double l2_norm(const std::vector<double> & v) noexcept {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

double rms_diff(const std::vector<double> & a, const std::vector<double> & b) noexcept {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(a.size()));
}

double dot_product(const std::vector<double> & a, const std::vector<double> & b) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

double l2_diff(const std::vector<double> & a, const std::vector<double> & b) noexcept {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return std::sqrt(s);
}

bool all_finite(const std::vector<double> & v) noexcept {
    for (double x : v) {
        if (!finite(x)) return false;
    }
    return true;
}

// Deterministic work-unit cost of an Anderson normal-equation solve + step.
int64_t anderson_ls_cost(int32_t dim, int32_t mk) noexcept {
    const int64_t d = static_cast<int64_t>(dim);
    const int64_t m = static_cast<int64_t>(mk);
    return d * (2 * m * m + 2 * m + 2) + m * m * m;
}

// ---------------------------------------------------------------------------
// Canonical receipt
// ---------------------------------------------------------------------------

void append_double(std::ostringstream & os, double v) {
    os << std::setprecision(17) << v;
}

std::string canonical_receipt(const Result & r) {
    std::ostringstream os;
    os << "ILP2" << kReceiptVersion;
    os << "|mode=" << static_cast<int32_t>(r.mode);
    os << "|status=" << static_cast<int32_t>(r.status);
    os << "|dim=" << r.h.size();
    os << "|rolled=" << (r.rolled_back ? 1 : 0);
    os << "|h=" << implicit_loop::sha256_hex(r.h.data(), r.h.size() * sizeof(double));
    os << "|evals=" << r.stats.evaluations;
    os << "|work=" << r.stats.work_units;
    os << "|iters=" << r.stats.iterations;
    os << "|acc=" << r.stats.accepted_steps;
    os << "|rej=" << r.stats.rejected_steps;
    os << "|roll=" << r.stats.rollbacks;
    os << "|fb=" << r.stats.fallbacks;
    os << "|rst=" << r.stats.restarts;
    os << "|sw=" << r.stats.controller_switches;
    os << "|odeatt=" << r.stats.ode_attempts;
    os << "|oderej=" << r.stats.ode_rejects;
    os << "|ban=" << r.stats.banach_steps;
    os << "|and=" << r.stats.anderson_steps;
    os << "|nes=" << r.stats.nesterov_steps;
    os << "|odest=" << r.stats.ode_steps;
    os << "|rnd=" << r.stats.random_steps;
    os << "|init=";
    append_double(os, r.stats.initial_residual);
    os << "|final=";
    append_double(os, r.stats.final_residual);
    os << "|best=";
    append_double(os, r.stats.best_residual);
    os << "|rate=";
    append_double(os, r.stats.convergence_rate);
    os << "|bex=" << (r.stats.budget_exhausted ? 1 : 0);
    os << "|cfg=" << static_cast<int32_t>(r.config.mode) << ',' << r.config.max_iters
       << ',' << r.config.eval_budget << ',' << r.config.work_budget << ',';
    append_double(os, r.config.tol);
    os << ',';
    append_double(os, r.config.damping);
    os << ',' << r.config.anderson_memory << ',';
    append_double(os, r.config.anderson_regularization);
    os << ',';
    append_double(os, r.config.trust_region);
    os << ',';
    append_double(os, r.config.momentum);
    os << ',';
    append_double(os, r.config.step_scale);
    os << ',';
    append_double(os, r.config.min_step);
    os << ',';
    append_double(os, r.config.max_step);
    os << ',';
    append_double(os, r.config.rtol);
    os << ',';
    append_double(os, r.config.atol);
    os << ',' << r.config.stall_window << ',';
    append_double(os, r.config.divergence_limit);
    os << ',' << r.config.restart_period << ',';
    append_double(os, r.config.relax_min);
    os << ',';
    append_double(os, r.config.relax_max);
    os << ',';
    append_double(os, r.config.backtrack_factor);
    os << ',';
    append_double(os, r.config.grow_factor);
    os << ',';
    append_double(os, r.config.rotate_threshold);
    os << ',';
    append_double(os, r.config.stiff_ratio);
    os << ',' << r.config.ode_max_attempts << ',' << r.config.hybrid_ode_kind << ',';
    append_double(os, r.config.tol_schedule_initial_scale);
    os << ',' << r.config.seed << ',';
    append_double(os, r.config.random_step_scale);
    return os.str();
}

// ---------------------------------------------------------------------------
// Anderson least squares (normal equations with pivot/conditioning guard).
// gs: history of residuals g = F(h) - h; min_gamma ||g_last - dG gamma||.
// ---------------------------------------------------------------------------

bool solve_anderson_ls(const std::vector<std::vector<double>> & gs, int32_t mk, double reg,
                       std::vector<double> & gamma) {
    if (mk <= 0) return false;
    const int32_t last = static_cast<int32_t>(gs.size()) - 1;
    if (last < mk) return false;
    const int32_t n = static_cast<int32_t>(gs.back().size());
    std::vector<std::vector<double>> a(static_cast<size_t>(mk),
                                       std::vector<double>(static_cast<size_t>(mk), 0.0));
    std::vector<double> b(static_cast<size_t>(mk), 0.0);
    double trace = 0.0;
    for (int32_t j = 0; j < mk; ++j) {
        for (int32_t k = 0; k < mk; ++k) {
            double s = 0.0;
            for (int32_t i = 0; i < n; ++i) {
                const double dfj = gs[static_cast<size_t>(last - j)][static_cast<size_t>(i)] -
                                   gs[static_cast<size_t>(last - j - 1)][static_cast<size_t>(i)];
                const double dfk = gs[static_cast<size_t>(last - k)][static_cast<size_t>(i)] -
                                   gs[static_cast<size_t>(last - k - 1)][static_cast<size_t>(i)];
                s += dfj * dfk;
            }
            a[static_cast<size_t>(j)][static_cast<size_t>(k)] = s;
        }
        double s = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            const double dfj = gs[static_cast<size_t>(last - j)][static_cast<size_t>(i)] -
                               gs[static_cast<size_t>(last - j - 1)][static_cast<size_t>(i)];
            s += dfj * gs[static_cast<size_t>(last)][static_cast<size_t>(i)];
        }
        b[static_cast<size_t>(j)] = s;
        trace += a[static_cast<size_t>(j)][static_cast<size_t>(j)];
    }
    const double scale = 1.0 + trace / static_cast<double>(mk);
    const double lambda = std::max(0.0, reg) * scale;
    for (int32_t j = 0; j < mk; ++j) a[static_cast<size_t>(j)][static_cast<size_t>(j)] += lambda;

    for (int32_t col = 0; col < mk; ++col) {
        int32_t pivot = col;
        double best = std::fabs(a[static_cast<size_t>(col)][static_cast<size_t>(col)]);
        for (int32_t r = col + 1; r < mk; ++r) {
            const double v = std::fabs(a[static_cast<size_t>(r)][static_cast<size_t>(col)]);
            if (v > best) {
                best = v;
                pivot = r;
            }
        }
        if (!finite(best) || best <= kPivotFloor * (1.0 + scale)) return false;
        if (pivot != col) {
            std::swap(a[static_cast<size_t>(pivot)], a[static_cast<size_t>(col)]);
            std::swap(b[static_cast<size_t>(pivot)], b[static_cast<size_t>(col)]);
        }
        const double inv = 1.0 / a[static_cast<size_t>(col)][static_cast<size_t>(col)];
        for (int32_t r = col + 1; r < mk; ++r) {
            const double factor = a[static_cast<size_t>(r)][static_cast<size_t>(col)] * inv;
            if (factor == 0.0) continue;
            for (int32_t k = col; k < mk; ++k) {
                a[static_cast<size_t>(r)][static_cast<size_t>(k)] -=
                    factor * a[static_cast<size_t>(col)][static_cast<size_t>(k)];
            }
            b[static_cast<size_t>(r)] -= factor * b[static_cast<size_t>(col)];
        }
    }
    gamma.assign(static_cast<size_t>(mk), 0.0);
    for (int32_t r = mk - 1; r >= 0; --r) {
        double s = b[static_cast<size_t>(r)];
        for (int32_t k = r + 1; k < mk; ++k) {
            s -= a[static_cast<size_t>(r)][static_cast<size_t>(k)] * gamma[static_cast<size_t>(k)];
        }
        const double d = a[static_cast<size_t>(r)][static_cast<size_t>(r)];
        if (!finite(d) || std::fabs(d) <= kPivotFloor * (1.0 + scale)) return false;
        gamma[static_cast<size_t>(r)] = s / d;
        if (!finite(gamma[static_cast<size_t>(r)])) return false;
    }
    return true;
}

constexpr double kDopriA[6][6] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0},
    {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0},
    {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0},
    {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0},
};
constexpr double kDopriB5[6] = {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0,
                               -2187.0 / 6784.0, 11.0 / 84.0};
constexpr double kDopriB4[7] = {5179.0 / 57600.0, 0.0, 7571.0 / 16695.0,
                                393.0 / 640.0, -92097.0 / 339200.0, 187.0 / 2100.0,
                                1.0 / 40.0};

// ---------------------------------------------------------------------------
// Solver driver
// ---------------------------------------------------------------------------

class Run {
public:
    Run(const Problem & p, const Config & c, const double * h0);
    Result execute();

private:
    enum class EvalStatus { Ok, Budget, OperatorError, NonFinite };
    enum class OdeOutcome { Accepted, Rejected, Budget, EvalError, MinStep };
    enum class AndStep { Ok, Fallback, Budget };
    enum class Act { Banach, Anderson, Nesterov, Ode };

    struct Hist {
        std::vector<std::vector<double>> hs;
        std::vector<std::vector<double>> gs;
        void reset(const std::vector<double> & h, const std::vector<double> & g) {
            hs.clear();
            gs.clear();
            hs.push_back(h);
            gs.push_back(g);
        }
        void push(const std::vector<double> & h, const std::vector<double> & g, int32_t m) {
            hs.push_back(h);
            gs.push_back(g);
            while (static_cast<int32_t>(hs.size()) > m + 1) {
                hs.erase(hs.begin());
                gs.erase(gs.begin());
            }
        }
        int32_t size() const { return static_cast<int32_t>(hs.size()); }
    };

    const Problem & p_;
    Config cfg_;
    int64_t work_budget_ = 0;
    int32_t dim_ = 0;

    int64_t evals_ = 0;
    int64_t work_ = 0;
    int32_t iters_ = 0;

    bool pre_failed_ = false;
    Status pre_ = Status::Converged;
    bool budget_exhausted_ = false;
    bool diverged_ = false;
    bool converged_ = false;
    bool stalled_ = false;
    bool nonfinite_ = false;
    bool op_error_ = false;

    double initial_res_ = 0.0;
    double last_res_ = kInf;
    double best_res_ = kInf;
    int32_t stagnant_ = 0;

    std::vector<double> h_;
    std::vector<double> f_;
    std::vector<double> g_;
    std::vector<double> best_h_;
    Stats stats_;

    EvalStatus evaluate(const std::vector<double> & in, std::vector<double> & out);
    Status eval_failure_status() const;
    bool affordable(int32_t evals_needed, int64_t internal_units) const;
    bool charge_work(int64_t units);
    void accept_iterate(const std::vector<double> & hc, const std::vector<double> & fc,
                        double res, int32_t iter);
    void rollback_candidate();
    Status decide_status() const;
    bool make_picard_candidate(double alpha, std::vector<double> & hc);
    AndStep build_anderson_step(const Hist & hist, int32_t m, double reg,
                                std::vector<double> & hc);
    OdeOutcome ode_attempt(bool dormand_prince, double & s, double tol_scale, int32_t iter,
                           Status & err_status);

    Status run_banach(bool fixed_count);
    Status run_heun();
    Status run_anderson_variant(bool restarted, bool scheduled);
    Status run_nesterov(bool adaptive);
    Status run_ode(bool dopri, bool schedule);
    Status run_hybrid();
    Status run_dopri_anderson();
    Status run_random();
    Result finish(Status status);
};

Run::Run(const Problem & p, const Config & c, const double * h0) : p_(p), cfg_(c) {
    if (p.dim <= 0 || p.eval == nullptr || h0 == nullptr) {
        pre_failed_ = true;
        pre_ = Status::NoDataEmpty;
        return;
    }
    if (!config_valid(c)) {
        pre_failed_ = true;
        pre_ = Status::NoDataInvalidConfig;
        return;
    }
    dim_ = p.dim;
    if (cfg_.work_budget > 0) {
        work_budget_ = cfg_.work_budget;
    } else {
        const int64_t d = static_cast<int64_t>(dim_);
        const int64_t per_eval = d * 64 + 2048;
        if (cfg_.eval_budget > 0 &&
            per_eval > (std::numeric_limits<int64_t>::max() / 2) / cfg_.eval_budget) {
            work_budget_ = std::numeric_limits<int64_t>::max() / 2;
        } else {
            work_budget_ = cfg_.eval_budget * per_eval;
        }
    }
    if (work_budget_ < static_cast<int64_t>(dim_)) {
        // Cannot even perform the mandatory initial probe.
        pre_failed_ = true;
        pre_ = Status::NoDataInvalidConfig;
        return;
    }
    h_.assign(h0, h0 + p.dim);
    if (!all_finite(h_)) {
        pre_failed_ = true;
        pre_ = Status::NoDataNonFinite;
        return;
    }
    if (evaluate(h_, f_) != EvalStatus::Ok) {
        pre_failed_ = true;
        pre_ = eval_failure_status();
        return;
    }
    g_.resize(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) g_[static_cast<size_t>(i)] = f_[static_cast<size_t>(i)] - h_[static_cast<size_t>(i)];
    const double res = rms_diff(f_, h_);
    initial_res_ = res;
    last_res_ = res;
    best_res_ = res;
    best_h_ = h_;
    stats_.initial_residual = res;
    stats_.best_residual = res;
    if (res <= cfg_.tol) converged_ = true;
}

Run::EvalStatus Run::evaluate(const std::vector<double> & in, std::vector<double> & out) {
    if (evals_ + 1 > cfg_.eval_budget || work_ + static_cast<int64_t>(dim_) > work_budget_) {
        budget_exhausted_ = true;
        return EvalStatus::Budget;
    }
    out.assign(static_cast<size_t>(dim_), 0.0);
    const int32_t rc = p_.eval(in.data(), out.data(), dim_, p_.ctx);
    ++evals_;
    work_ += static_cast<int64_t>(dim_);
    if (rc != 0) {
        if (!all_finite(out)) {
            nonfinite_ = true;
            return EvalStatus::NonFinite;
        }
        op_error_ = true;
        return EvalStatus::OperatorError;
    }
    if (!all_finite(out)) {
        nonfinite_ = true;
        return EvalStatus::NonFinite;
    }
    return EvalStatus::Ok;
}

Status Run::eval_failure_status() const {
    if (nonfinite_) {
        if (diverged_ || l2_norm(h_) > 1e6) return Status::Diverged;
        return Status::NoDataNonFinite;
    }
    return Status::NoDataOperatorError;
}

bool Run::affordable(int32_t evals_needed, int64_t internal_units) const {
    if (evals_needed < 0 || internal_units < 0) return false;
    if (evals_ + evals_needed > cfg_.eval_budget) return false;
    const int64_t need_work =
        static_cast<int64_t>(evals_needed) * static_cast<int64_t>(dim_) + internal_units;
    if (need_work > work_budget_ - work_) return false;
    return true;
}

bool Run::charge_work(int64_t units) {
    if (units <= 0) return true;
    if (units > work_budget_ - work_) {
        budget_exhausted_ = true;
        return false;
    }
    work_ += units;
    return true;
}

void Run::accept_iterate(const std::vector<double> & hc, const std::vector<double> & fc,
                         double res, int32_t iter) {
    h_ = hc;
    f_ = fc;
    g_.resize(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) {
        g_[static_cast<size_t>(i)] = f_[static_cast<size_t>(i)] - h_[static_cast<size_t>(i)];
    }
    last_res_ = res;
    if (finite(res) && res < best_res_) {
        best_res_ = res;
        best_h_ = h_;
        stats_.best_residual = res;
        stagnant_ = 0;
    } else {
        ++stagnant_;
    }
    if (!finite(res) ||
        res > cfg_.divergence_limit * std::max(initial_res_, 1.0)) {
        diverged_ = true;
    }
    const double hn = l2_norm(h_);
    if (!finite(hn) || hn > kHardMaxNorm) diverged_ = true;
    if (finite(res) && res <= cfg_.tol) converged_ = true;
    iters_ = iter;
}

void Run::rollback_candidate() {
    ++stats_.rejected_steps;
    ++stats_.rollbacks;
    ++stagnant_;
}

Status Run::decide_status() const {
    if (converged_ || (finite(best_res_) && best_res_ <= cfg_.tol)) return Status::Converged;
    if (diverged_) return Status::Diverged;
    if (stalled_) return Status::Stalled;
    if (stagnant_ >= cfg_.stall_window) {
        if (last_res_ > 2.0 * std::max(initial_res_, best_res_)) return Status::Diverged;
        return Status::Stalled;
    }
    return Status::MaxIters;
}

bool Run::make_picard_candidate(double alpha, std::vector<double> & hc) {
    if (!charge_work(4 * static_cast<int64_t>(dim_))) return false;
    hc.resize(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) {
        hc[static_cast<size_t>(i)] =
            h_[static_cast<size_t>(i)] + alpha * g_[static_cast<size_t>(i)];
    }
    return true;
}

Run::AndStep Run::build_anderson_step(const Hist & hist, int32_t m, double reg,
                                      std::vector<double> & hc) {
    const int32_t m_eff = clamp_i32(m, kMinAndersonMemory, kMaxAndersonMemory);
    const int32_t mk = (hist.size() >= 2) ? std::min<int32_t>(m_eff, hist.size() - 1) : 0;
    if (mk <= 0) return AndStep::Fallback;
    const int64_t cost = anderson_ls_cost(dim_, mk) +
                         static_cast<int64_t>(dim_) * (2 * static_cast<int64_t>(mk) + 4);
    if (!charge_work(cost)) return AndStep::Budget;
    std::vector<double> gamma;
    if (!solve_anderson_ls(hist.gs, mk, reg, gamma)) return AndStep::Fallback;
    const int32_t last = hist.size() - 1;
    const double beta = cfg_.damping;
    std::vector<double> step(static_cast<size_t>(dim_), 0.0);
    for (int32_t i = 0; i < dim_; ++i) {
        step[static_cast<size_t>(i)] = beta * g_[static_cast<size_t>(i)];
    }
    for (int32_t j = 0; j < mk; ++j) {
        const double gj = gamma[static_cast<size_t>(j)];
        for (int32_t i = 0; i < dim_; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const double dx = hist.hs[static_cast<size_t>(last - j)][idx] -
                              hist.hs[static_cast<size_t>(last - j - 1)][idx];
            const double dg = hist.gs[static_cast<size_t>(last - j)][idx] -
                              hist.gs[static_cast<size_t>(last - j - 1)][idx];
            step[idx] -= gj * (dx + beta * dg);
        }
    }
    bool ok = all_finite(step);
    if (ok && l2_norm(step) > cfg_.trust_region * (1.0 + l2_norm(h_))) ok = false;
    if (!ok) return AndStep::Fallback;
    hc.resize(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) {
        hc[static_cast<size_t>(i)] = h_[static_cast<size_t>(i)] + step[static_cast<size_t>(i)];
    }
    return AndStep::Ok;
}

Run::OdeOutcome Run::ode_attempt(bool dormand_prince, double & s, double tol_scale,
                                 int32_t iter, Status & err_status) {
    const int32_t need_evals = dormand_prince ? 6 : 3;
    const int64_t internal =
        dormand_prince ? 56 * static_cast<int64_t>(dim_) : 16 * static_cast<int64_t>(dim_);
    if (!affordable(need_evals, internal)) {
        budget_exhausted_ = true;
        return OdeOutcome::Budget;
    }
    if (!charge_work(internal)) return OdeOutcome::Budget;

    if (dormand_prince) {
        std::vector<std::vector<double>> k(7, std::vector<double>(static_cast<size_t>(dim_), 0.0));
        k[0] = g_;
        for (int32_t st = 1; st <= 5; ++st) {
            std::vector<double> hs(static_cast<size_t>(dim_));
            for (int32_t i = 0; i < dim_; ++i) {
                const size_t idx = static_cast<size_t>(i);
                double acc = 0.0;
                for (int32_t j = 0; j < st; ++j) {
                    acc += kDopriA[st][j] * k[static_cast<size_t>(j)][idx];
                }
                hs[idx] = h_[idx] + s * acc;
            }
            std::vector<double> fs;
            const EvalStatus es = evaluate(hs, fs);
            if (es == EvalStatus::Budget) return OdeOutcome::Budget;
            if (es != EvalStatus::Ok) {
                err_status = eval_failure_status();
                return OdeOutcome::EvalError;
            }
            for (int32_t i = 0; i < dim_; ++i) {
                const size_t idx = static_cast<size_t>(i);
                k[static_cast<size_t>(st)][idx] = fs[idx] - hs[idx];
            }
        }
        std::vector<double> h5(static_cast<size_t>(dim_));
        for (int32_t i = 0; i < dim_; ++i) {
            const size_t idx = static_cast<size_t>(i);
            double acc = 0.0;
            for (int32_t j = 0; j < 6; ++j) {
                acc += kDopriB5[j] * k[static_cast<size_t>(j)][idx];
            }
            h5[idx] = h_[idx] + s * acc;
        }
        std::vector<double> f5;
        const EvalStatus es5 = evaluate(h5, f5);
        if (es5 == EvalStatus::Budget) return OdeOutcome::Budget;
        if (es5 != EvalStatus::Ok) {
            err_status = eval_failure_status();
            return OdeOutcome::EvalError;
        }
        for (int32_t i = 0; i < dim_; ++i) {
            const size_t idx = static_cast<size_t>(i);
            k[6][idx] = f5[idx] - h5[idx];
        }
        double err_sum = 0.0;
        for (int32_t i = 0; i < dim_; ++i) {
            const size_t idx = static_cast<size_t>(i);
            double e = 0.0;
            for (int32_t j = 0; j < 7; ++j) {
                const double b5 = (j < 6) ? kDopriB5[j] : 0.0;
                e += (b5 - kDopriB4[j]) * k[static_cast<size_t>(j)][idx];
            }
            e *= s;
            const double sc = cfg_.atol * tol_scale +
                              cfg_.rtol * tol_scale * std::max(std::fabs(h_[idx]), std::fabs(h5[idx]));
            const double en = (sc > 0.0) ? e / sc : 0.0;
            err_sum += en * en;
        }
        const double err_norm = std::sqrt(err_sum / static_cast<double>(dim_));
        if (!finite(err_norm)) {
            ++stats_.ode_attempts;
            ++stats_.ode_rejects;
            ++stats_.rejected_steps;
            ++stats_.rollbacks;
            if (diverged_ || l2_norm(h_) > 1e6) {
                err_status = Status::Diverged;
            } else {
                err_status = Status::NoDataNonFinite;
            }
            return OdeOutcome::EvalError;
        }
        if (err_norm <= 1.0) {
            accept_iterate(h5, f5, rms_diff(f5, h5), iter);
            ++stats_.accepted_steps;
            ++stats_.ode_steps;
            ++stats_.ode_attempts;
            double fac = (err_norm > 0.0) ? 0.9 * std::pow(err_norm, -0.2) : 5.0;
            fac = clamp_finite(fac, 0.2, 5.0, 1.0);
            s = clamp_finite(s * fac, cfg_.min_step, cfg_.max_step, cfg_.max_step);
            return OdeOutcome::Accepted;
        }
        ++stats_.ode_attempts;
        ++stats_.ode_rejects;
        ++stats_.rejected_steps;
        ++stats_.rollbacks;
        double fac = 0.9 * std::pow(err_norm, -0.2);
        fac = clamp_finite(fac, 0.1, 0.5, 0.5);
        s *= fac;
        if (s < cfg_.min_step) return OdeOutcome::MinStep;
        return OdeOutcome::Rejected;
    }

    // Cheap DOPRI subset: Bogacki-Shampine RK23 3(2) with FSAL, 3 evals/step.
    const std::vector<double> & k1 = g_;
    std::vector<double> h2(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) {
        const size_t idx = static_cast<size_t>(i);
        h2[idx] = h_[idx] + 0.5 * s * k1[idx];
    }
    std::vector<double> f2;
    EvalStatus es = evaluate(h2, f2);
    if (es == EvalStatus::Budget) return OdeOutcome::Budget;
    if (es != EvalStatus::Ok) {
        err_status = eval_failure_status();
        return OdeOutcome::EvalError;
    }
    std::vector<double> k2(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) {
        const size_t idx = static_cast<size_t>(i);
        k2[idx] = f2[idx] - h2[idx];
    }
    std::vector<double> h3s(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) {
        const size_t idx = static_cast<size_t>(i);
        h3s[idx] = h_[idx] + 0.75 * s * k2[idx];
    }
    std::vector<double> f3s;
    es = evaluate(h3s, f3s);
    if (es == EvalStatus::Budget) return OdeOutcome::Budget;
    if (es != EvalStatus::Ok) {
        err_status = eval_failure_status();
        return OdeOutcome::EvalError;
    }
    std::vector<double> k3(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) {
        const size_t idx = static_cast<size_t>(i);
        k3[idx] = f3s[idx] - h3s[idx];
    }
    std::vector<double> hnew(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) {
        const size_t idx = static_cast<size_t>(i);
        hnew[idx] = h_[idx] + s * ((2.0 / 9.0) * k1[idx] + (1.0 / 3.0) * k2[idx] +
                                   (4.0 / 9.0) * k3[idx]);
    }
    std::vector<double> fnew;
    es = evaluate(hnew, fnew);
    if (es == EvalStatus::Budget) return OdeOutcome::Budget;
    if (es != EvalStatus::Ok) {
        err_status = eval_failure_status();
        return OdeOutcome::EvalError;
    }
    std::vector<double> k4(static_cast<size_t>(dim_));
    for (int32_t i = 0; i < dim_; ++i) {
        const size_t idx = static_cast<size_t>(i);
        k4[idx] = fnew[idx] - hnew[idx];
    }
    const double e1 = 2.0 / 9.0 - 7.0 / 24.0;
    const double e2 = 1.0 / 3.0 - 1.0 / 4.0;
    const double e3 = 4.0 / 9.0 - 1.0 / 3.0;
    const double e4 = -1.0 / 8.0;
    double err_sum = 0.0;
    for (int32_t i = 0; i < dim_; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const double e = s * (e1 * k1[idx] + e2 * k2[idx] + e3 * k3[idx] + e4 * k4[idx]);
        const double sc = cfg_.atol * tol_scale +
                          cfg_.rtol * tol_scale * std::max(std::fabs(h_[idx]), std::fabs(hnew[idx]));
        const double en = (sc > 0.0) ? e / sc : 0.0;
        err_sum += en * en;
    }
    const double err_norm = std::sqrt(err_sum / static_cast<double>(dim_));
    if (!finite(err_norm)) {
        ++stats_.ode_attempts;
        ++stats_.ode_rejects;
        ++stats_.rejected_steps;
        ++stats_.rollbacks;
        if (diverged_ || l2_norm(h_) > 1e6) {
            err_status = Status::Diverged;
        } else {
            err_status = Status::NoDataNonFinite;
        }
        return OdeOutcome::EvalError;
    }
    if (err_norm <= 1.0) {
        accept_iterate(hnew, fnew, rms_diff(fnew, hnew), iter);
        ++stats_.accepted_steps;
        ++stats_.ode_steps;
        ++stats_.ode_attempts;
        double fac = (err_norm > 0.0) ? 0.9 * std::pow(err_norm, -1.0 / 3.0) : 5.0;
        fac = clamp_finite(fac, 0.2, 5.0, 1.0);
        s = clamp_finite(s * fac, cfg_.min_step, cfg_.max_step, cfg_.max_step);
        return OdeOutcome::Accepted;
    }
    ++stats_.ode_attempts;
    ++stats_.ode_rejects;
    ++stats_.rejected_steps;
    ++stats_.rollbacks;
    double fac = 0.9 * std::pow(err_norm, -1.0 / 3.0);
    fac = clamp_finite(fac, 0.1, 0.5, 0.5);
    s *= fac;
    if (s < cfg_.min_step) return OdeOutcome::MinStep;
    return OdeOutcome::Rejected;
}

Status Run::run_banach(bool fixed_count) {
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        std::vector<double> hc;
        if (!make_picard_candidate(cfg_.damping, hc)) break;
        std::vector<double> fc;
        const EvalStatus es = evaluate(hc, fc);
        if (es == EvalStatus::Budget) break;
        if (es != EvalStatus::Ok) return eval_failure_status();
        const double res_new = rms_diff(fc, hc);
        accept_iterate(hc, fc, res_new, it);
        ++stats_.banach_steps;
        ++stats_.accepted_steps;
        if (!fixed_count) {
            if (converged_) return Status::Converged;
            if (diverged_) return Status::Diverged;
            if (stagnant_ >= cfg_.stall_window) break;
        } else {
            if (diverged_) break;
            if (converged_) continue; // fixed-count control keeps spending its budget
        }
    }
    if (fixed_count && diverged_) return Status::Diverged;
    return decide_status();
}

Status Run::run_heun() {
    double s = clamp_finite(cfg_.step_scale, cfg_.min_step, cfg_.max_step, 1.0);
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        if (!affordable(2, 6 * static_cast<int64_t>(dim_))) {
            budget_exhausted_ = true;
            break;
        }
        if (!charge_work(6 * static_cast<int64_t>(dim_))) break;
        std::vector<double> h2(static_cast<size_t>(dim_));
        for (int32_t i = 0; i < dim_; ++i) {
            const size_t idx = static_cast<size_t>(i);
            h2[idx] = h_[idx] + s * g_[idx];
        }
        std::vector<double> f2;
        EvalStatus es = evaluate(h2, f2);
        if (es == EvalStatus::Budget) break;
        if (es != EvalStatus::Ok) return eval_failure_status();
        std::vector<double> k2(static_cast<size_t>(dim_));
        for (int32_t i = 0; i < dim_; ++i) {
            const size_t idx = static_cast<size_t>(i);
            k2[idx] = f2[idx] - h2[idx];
        }
        std::vector<double> hnew(static_cast<size_t>(dim_));
        for (int32_t i = 0; i < dim_; ++i) {
            const size_t idx = static_cast<size_t>(i);
            hnew[idx] = h_[idx] + 0.5 * s * (g_[idx] + k2[idx]);
        }
        std::vector<double> fnew;
        es = evaluate(hnew, fnew);
        if (es == EvalStatus::Budget) break;
        if (es != EvalStatus::Ok) return eval_failure_status();
        const double res_new = rms_diff(fnew, hnew);
        accept_iterate(hnew, fnew, res_new, it);
        ++stats_.accepted_steps;
        if (converged_) return Status::Converged;
        if (diverged_) return Status::Diverged;
        if (stagnant_ >= cfg_.stall_window) break;
    }
    return decide_status();
}

Status Run::run_anderson_variant(bool restarted, bool scheduled) {
    Hist hist;
    hist.reset(h_, g_);
    double res = initial_res_;
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        iters_ = it;
        if (!affordable(1, 0)) {
            budget_exhausted_ = true;
            break;
        }
        if (restarted && it > 1 && cfg_.restart_period > 0 &&
            ((it - 1) % cfg_.restart_period == 0)) {
            hist.reset(h_, g_);
            ++stats_.restarts;
        }
        int32_t m = cfg_.anderson_memory;
        double reg = cfg_.anderson_regularization;
        if (scheduled) {
            const int32_t ramp = std::max<int32_t>(1, cfg_.restart_period);
            const int32_t steps = (it - 1) / ramp;
            m = std::min<int32_t>(cfg_.anderson_memory, 2 + steps);
            const double decay = std::pow(0.5, static_cast<double>(steps));
            reg = std::max(cfg_.anderson_regularization, 1e-2 * decay);
        }
        std::vector<double> hc;
        const AndStep as = build_anderson_step(hist, m, reg, hc);
        if (as == AndStep::Budget) break;
        bool used_banach = false;
        if (as == AndStep::Fallback) {
            ++stats_.fallbacks;
            used_banach = true;
            if (!make_picard_candidate(cfg_.damping, hc)) break;
        }
        std::vector<double> fc;
        EvalStatus es = evaluate(hc, fc);
        if (es == EvalStatus::Budget) break;
        if (es != EvalStatus::Ok) return eval_failure_status();
        double res_new = rms_diff(fc, hc);
        if (!used_banach && res_new > (1.0 + kGuardImprove) * res) {
            ++stats_.rejected_steps;
            ++stats_.rollbacks;
            ++stats_.fallbacks;
            if (!make_picard_candidate(cfg_.damping, hc)) break;
            es = evaluate(hc, fc);
            if (es == EvalStatus::Budget) break;
            if (es != EvalStatus::Ok) return eval_failure_status();
            res_new = rms_diff(fc, hc);
            hist.reset(h_, g_);
            ++stats_.restarts;
            used_banach = true;
        }
        const std::vector<double> g_before = g_;
        accept_iterate(hc, fc, res_new, it);
        bool do_restart = false;
        if (restarted && !used_banach) {
            const double ng = l2_norm(g_);
            const double nb = l2_norm(g_before);
            const double cosv = (ng > 0.0 && nb > 0.0) ? dot_product(g_, g_before) / (ng * nb) : 1.0;
            if (res_new > res || cosv < cfg_.rotate_threshold) do_restart = true;
        }
        if (do_restart) {
            hist.reset(h_, g_);
            ++stats_.restarts;
        } else {
            hist.push(h_, g_, cfg_.anderson_memory);
        }
        ++stats_.accepted_steps;
        if (used_banach) {
            ++stats_.banach_steps;
        } else {
            ++stats_.anderson_steps;
        }
        res = res_new;
        if (converged_) return Status::Converged;
        if (diverged_) return Status::Diverged;
        if (stagnant_ >= cfg_.stall_window) break;
    }
    return decide_status();
}

Status Run::run_nesterov(bool adaptive) {
    double alpha = adaptive
                       ? clamp_finite(cfg_.damping, cfg_.relax_min, cfg_.relax_max, cfg_.damping)
                       : cfg_.damping;
    std::vector<double> prev_h = h_;
    double res = initial_res_;
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        iters_ = it;
        if (!affordable(1, 6 * static_cast<int64_t>(dim_))) {
            budget_exhausted_ = true;
            break;
        }
        if (!charge_work(6 * static_cast<int64_t>(dim_))) break;
        double mu = std::min(cfg_.momentum,
                             cfg_.momentum * static_cast<double>(it) / static_cast<double>(it + 3));
        if (adaptive && stagnant_ > 0) mu = 0.0;
        std::vector<double> delta(static_cast<size_t>(dim_));
        for (int32_t i = 0; i < dim_; ++i) {
            const size_t idx = static_cast<size_t>(i);
            delta[idx] = alpha * g_[idx] + mu * (h_[idx] - prev_h[idx]);
        }
        const double max_delta = cfg_.trust_region * (1.0 + l2_norm(h_));
        const double dn = l2_norm(delta);
        double scale = 1.0;
        if (dn > max_delta) {
            scale = max_delta / dn;
            ++stats_.fallbacks;
        }
        std::vector<double> hc(static_cast<size_t>(dim_));
        for (int32_t i = 0; i < dim_; ++i) {
            const size_t idx = static_cast<size_t>(i);
            hc[idx] = h_[idx] + scale * delta[idx];
        }
        std::vector<double> fc;
        EvalStatus es = evaluate(hc, fc);
        if (es == EvalStatus::Budget) break;
        if (es != EvalStatus::Ok) return eval_failure_status();
        double res_new = rms_diff(fc, hc);

        if (!adaptive) {
            const std::vector<double> old_h = h_;
            accept_iterate(hc, fc, res_new, it);
            ++stats_.nesterov_steps;
            ++stats_.accepted_steps;
            if (res_new > (1.0 + kGuardImprove) * res && mu > 0.0) {
                prev_h = h_; // adaptive momentum restart
                ++stats_.fallbacks;
                ++stats_.restarts;
            } else {
                prev_h = old_h;
            }
            res = res_new;
            if (converged_) return Status::Converged;
            if (diverged_) return Status::Diverged;
            if (stagnant_ >= cfg_.stall_window) break;
            continue;
        }

        // Adaptive-relaxation Nesterov: reject regressions, backtrack alpha.
        int32_t retries = 0;
        while (res_new > res && retries < 2 &&
               affordable(1, 6 * static_cast<int64_t>(dim_))) {
            rollback_candidate();
            ++stats_.fallbacks;
            ++stats_.restarts;
            alpha = std::max(cfg_.relax_min, alpha * cfg_.backtrack_factor);
            prev_h = h_;
            if (!charge_work(6 * static_cast<int64_t>(dim_))) break;
            ++retries;
            for (int32_t i = 0; i < dim_; ++i) {
                const size_t idx = static_cast<size_t>(i);
                delta[idx] = alpha * g_[idx];
            }
            const double dn2 = l2_norm(delta);
            double sc2 = 1.0;
            if (dn2 > max_delta) sc2 = max_delta / dn2;
            for (int32_t i = 0; i < dim_; ++i) {
                const size_t idx = static_cast<size_t>(i);
                hc[idx] = h_[idx] + sc2 * delta[idx];
            }
            fc.clear();
            es = evaluate(hc, fc);
            if (es == EvalStatus::Budget) {
                budget_exhausted_ = true;
                break;
            }
            if (es != EvalStatus::Ok) return eval_failure_status();
            res_new = rms_diff(fc, hc);
        }
        if (res_new > res) {
            ++stagnant_;
            if (!finite(res_new) ||
                res_new > cfg_.divergence_limit * std::max(initial_res_, 1.0) ||
                l2_norm(hc) > kHardMaxNorm) {
                diverged_ = true;
                return Status::Diverged;
            }
            continue;
        }
        const std::vector<double> old_h = h_;
        const std::vector<double> g_before = g_;
        if (res_new < res * (1.0 - kGuardImprove)) {
            alpha = std::min(cfg_.relax_max, alpha * cfg_.grow_factor);
        }
        accept_iterate(hc, fc, res_new, it);
        ++stats_.nesterov_steps;
        ++stats_.accepted_steps;
        prev_h = old_h;
        const double ng = l2_norm(g_);
        const double nb = l2_norm(g_before);
        const double cosv = (ng > 0.0 && nb > 0.0) ? dot_product(g_, g_before) / (ng * nb) : 1.0;
        if (cosv < cfg_.rotate_threshold) {
            prev_h = h_;
            ++stats_.restarts;
            alpha = std::max(cfg_.relax_min, alpha * cfg_.backtrack_factor);
        }
        res = res_new;
        if (converged_) return Status::Converged;
        if (diverged_) return Status::Diverged;
        if (stagnant_ >= cfg_.stall_window) break;
    }
    return decide_status();
}

Status Run::run_ode(bool dopri, bool schedule) {
    double s = clamp_finite(cfg_.step_scale, cfg_.min_step, cfg_.max_step, 1.0);
    double tol_scale = schedule
                           ? clamp_finite(cfg_.tol_schedule_initial_scale, 1.0, 1e9, 1.0)
                           : 1.0;
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        Status err_st = Status::MaxIters;
        const OdeOutcome oc = ode_attempt(dopri, s, tol_scale, it, err_st);
        if (oc == OdeOutcome::Budget) break;
        iters_ = it;
        if (oc == OdeOutcome::EvalError) return err_st;
        if (oc == OdeOutcome::MinStep) {
            stalled_ = true;
            return Status::Stalled;
        }
        if (oc == OdeOutcome::Accepted) {
            if (schedule) tol_scale = std::max(1.0, tol_scale * 0.5);
            if (converged_) return Status::Converged;
            if (diverged_) return Status::Diverged;
            if (stagnant_ >= cfg_.stall_window) break;
        }
    }
    return decide_status();
}

Status Run::run_hybrid() {
    Hist hist;
    hist.reset(h_, g_);
    std::vector<double> prev_h = h_;
    double alpha = clamp_finite(cfg_.damping, cfg_.relax_min, cfg_.relax_max, cfg_.damping);
    double ode_s = clamp_finite(cfg_.step_scale, cfg_.min_step, cfg_.max_step, 1.0);
    double res = initial_res_;
    bool have_diag = false;
    std::vector<double> diag_prev_h;
    std::vector<double> diag_prev_g;
    double diag_prev_res = initial_res_;
    Act last_act = Act::Banach;
    bool have_act = false;
    int32_t ode_used = 0;
    const bool ode_dopri = (cfg_.hybrid_ode_kind != 0);
    const int32_t ode_evals = ode_dopri ? 6 : 3;
    const int64_t ode_internal = (ode_dopri ? 56 : 16) * static_cast<int64_t>(dim_);

    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        if (!affordable(1, 0)) {
            budget_exhausted_ = true;
            break;
        }
        double rho = 1.0;
        double cosv = 1.0;
        double lip = 0.0;
        if (have_diag) {
            rho = (diag_prev_res > 1e-300) ? (res / diag_prev_res) : ((res > 0.0) ? 1e3 : 0.0);
            const double ng = l2_norm(g_);
            const double npg = l2_norm(diag_prev_g);
            if (ng > 0.0 && npg > 0.0) cosv = dot_product(g_, diag_prev_g) / (ng * npg);
            const double dh = l2_diff(h_, diag_prev_h);
            if (dh > 1e-300) lip = l2_diff(g_, diag_prev_g) / dh;
        }
        const bool osc = have_diag && (cosv < cfg_.rotate_threshold ||
                                       res > diag_prev_res * (1.0 + kGuardImprove));

        Act act = Act::Banach;
        if (!have_diag) {
            act = Act::Banach; // probe
        } else if (osc || rho > 1.0) {
            if (last_act == Act::Anderson && stagnant_ >= 2 &&
                ode_used < cfg_.ode_max_attempts && affordable(ode_evals, ode_internal)) {
                act = Act::Ode;
            } else if (last_act == Act::Anderson && stagnant_ >= 3) {
                act = Act::Nesterov;
            } else {
                act = Act::Anderson;
            }
        } else if (stagnant_ >= 2 && ode_used < cfg_.ode_max_attempts &&
                   affordable(ode_evals, ode_internal)) {
            act = Act::Ode;
        } else if (rho < 0.5 && lip < 0.5 && stagnant_ == 0) {
            act = Act::Banach;
        } else if (rho >= 0.5 || lip >= cfg_.stiff_ratio || stagnant_ >= 1) {
            act = Act::Anderson;
        } else {
            act = Act::Banach;
        }
        if (act == Act::Ode) {
            if (ode_used >= cfg_.ode_max_attempts || !affordable(ode_evals, ode_internal)) {
                act = Act::Anderson;
                ++stats_.fallbacks;
            }
        }
        if (!have_act || act != last_act) {
            ++stats_.controller_switches;
            last_act = act;
            have_act = true;
        }
        const double res_before_act = res;
        iters_ = it;
        bool accepted_iter = false;

        if (act == Act::Banach) {
            std::vector<double> hc;
            if (!make_picard_candidate(alpha, hc)) break;
            std::vector<double> fc;
            const EvalStatus es = evaluate(hc, fc);
            if (es == EvalStatus::Budget) break;
            if (es != EvalStatus::Ok) return eval_failure_status();
            const double res_new = rms_diff(fc, hc);
            const bool huge = !finite(res_new) ||
                              res_new > cfg_.divergence_limit * std::max(initial_res_, 1.0) ||
                              l2_norm(hc) > kHardMaxNorm;
            if (huge) {
                ++stats_.rejected_steps;
                ++stats_.rollbacks;
                diverged_ = true;
                break;
            }
            if (res_new > (1.0 + kGuardImprove) * res) {
                rollback_candidate();
                ++stats_.fallbacks;
                alpha = std::max(cfg_.relax_min, alpha * cfg_.backtrack_factor);
            } else {
                accept_iterate(hc, fc, res_new, it);
                hist.push(h_, g_, cfg_.anderson_memory);
                ++stats_.banach_steps;
                ++stats_.accepted_steps;
                if (res_new < res * (1.0 - kGuardImprove)) {
                    alpha = std::min(cfg_.relax_max, alpha * cfg_.grow_factor);
                }
                res = rms_diff(f_, h_);
                accepted_iter = true;
            }
        } else if (act == Act::Anderson) {
            std::vector<double> hc;
            const AndStep as = build_anderson_step(hist, cfg_.anderson_memory,
                                                   cfg_.anderson_regularization, hc);
            if (as == AndStep::Budget) break;
            bool used_banach = false;
            if (as == AndStep::Fallback) {
                ++stats_.fallbacks;
                used_banach = true;
                if (!make_picard_candidate(alpha, hc)) break;
            }
            std::vector<double> fc;
            const EvalStatus es = evaluate(hc, fc);
            if (es == EvalStatus::Budget) break;
            if (es != EvalStatus::Ok) return eval_failure_status();
            const double res_new = rms_diff(fc, hc);
            const bool huge = !finite(res_new) ||
                              res_new > cfg_.divergence_limit * std::max(initial_res_, 1.0) ||
                              l2_norm(hc) > kHardMaxNorm;
            if (huge) {
                ++stats_.rejected_steps;
                ++stats_.rollbacks;
                diverged_ = true;
                break;
            }
            if (res_new > (1.0 + kGuardImprove) * res) {
                rollback_candidate();
                ++stats_.fallbacks;
                hist.reset(h_, g_);
                ++stats_.restarts;
                if (alpha > cfg_.relax_min) {
                    alpha = std::max(cfg_.relax_min, alpha * cfg_.backtrack_factor);
                }
            } else {
                accept_iterate(hc, fc, res_new, it);
                hist.push(h_, g_, cfg_.anderson_memory);
                ++stats_.accepted_steps;
                if (used_banach) {
                    ++stats_.banach_steps;
                } else {
                    ++stats_.anderson_steps;
                }
                res = res_new;
                accepted_iter = true;
            }
        } else if (act == Act::Nesterov) {
            if (!affordable(1, 6 * static_cast<int64_t>(dim_))) {
                budget_exhausted_ = true;
                break;
            }
            if (!charge_work(6 * static_cast<int64_t>(dim_))) break;
            const double mu = std::min(cfg_.momentum,
                                       cfg_.momentum * static_cast<double>(it) /
                                           static_cast<double>(it + 3));
            std::vector<double> delta(static_cast<size_t>(dim_));
            for (int32_t i = 0; i < dim_; ++i) {
                const size_t idx = static_cast<size_t>(i);
                delta[idx] = alpha * g_[idx] + mu * (h_[idx] - prev_h[idx]);
            }
            const double max_delta = cfg_.trust_region * (1.0 + l2_norm(h_));
            const double dn = l2_norm(delta);
            double scale = 1.0;
            if (dn > max_delta) {
                scale = max_delta / dn;
                ++stats_.fallbacks;
            }
            std::vector<double> hc(static_cast<size_t>(dim_));
            for (int32_t i = 0; i < dim_; ++i) {
                const size_t idx = static_cast<size_t>(i);
                hc[idx] = h_[idx] + scale * delta[idx];
            }
            std::vector<double> fc;
            const EvalStatus es = evaluate(hc, fc);
            if (es == EvalStatus::Budget) break;
            if (es != EvalStatus::Ok) return eval_failure_status();
            const double res_new = rms_diff(fc, hc);
            const bool huge = !finite(res_new) ||
                              res_new > cfg_.divergence_limit * std::max(initial_res_, 1.0) ||
                              l2_norm(hc) > kHardMaxNorm;
            if (huge) {
                ++stats_.rejected_steps;
                ++stats_.rollbacks;
                diverged_ = true;
                break;
            }
            if (res_new > (1.0 + kGuardImprove) * res) {
                rollback_candidate();
                ++stats_.fallbacks;
                ++stats_.restarts;
                prev_h = h_;
                alpha = std::max(cfg_.relax_min, alpha * cfg_.backtrack_factor);
            } else {
                const std::vector<double> old_h = h_;
                accept_iterate(hc, fc, res_new, it);
                hist.push(h_, g_, cfg_.anderson_memory);
                prev_h = old_h;
                ++stats_.nesterov_steps;
                ++stats_.accepted_steps;
                res = res_new;
                accepted_iter = true;
            }
        } else { // Ode
            Status err_st = Status::MaxIters;
            const OdeOutcome oc = ode_attempt(ode_dopri, ode_s, 1.0, it, err_st);
            ++ode_used;
            if (oc == OdeOutcome::Budget) break;
            if (oc == OdeOutcome::EvalError) return err_st;
            if (oc == OdeOutcome::Accepted) {
                hist.push(h_, g_, cfg_.anderson_memory);
                res = rms_diff(f_, h_);
                accepted_iter = true;
            } else {
                ++stagnant_;
            }
        }

        if (accepted_iter) {
            if (res > res_before_act * (1.0 + kGuardImprove)) {
                hist.reset(h_, g_);
                ++stats_.restarts;
                alpha = std::max(cfg_.relax_min, alpha * cfg_.backtrack_factor);
            }
            if (converged_) return Status::Converged;
            if (diverged_) return Status::Diverged;
        }
        diag_prev_h = h_;
        diag_prev_g = g_;
        diag_prev_res = res;
        have_diag = true;
        if (diverged_) return Status::Diverged;
        if (stagnant_ >= cfg_.stall_window) break;
        if (budget_exhausted_) break;
    }
    return decide_status();
}

Status Run::run_dopri_anderson() {
    Hist hist;
    hist.reset(h_, g_);
    double ode_s = clamp_finite(cfg_.step_scale, cfg_.min_step, cfg_.max_step, 1.0);
    double res = initial_res_;
    int32_t ode_used = 0;
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        iters_ = it;
        if (!affordable(1, 0)) {
            budget_exhausted_ = true;
            break;
        }
        bool use_dopri = false;
        if (ode_used < cfg_.ode_max_attempts && affordable(6, 56 * static_cast<int64_t>(dim_))) {
            double cosv = 1.0;
            if (hist.size() >= 2) {
                const double ng = l2_norm(g_);
                const double np = l2_norm(hist.gs[static_cast<size_t>(hist.size() - 2)]);
                if (ng > 0.0 && np > 0.0) {
                    cosv = dot_product(g_, hist.gs[static_cast<size_t>(hist.size() - 2)]) / (ng * np);
                }
            }
            if (stagnant_ >= 1 || cosv < cfg_.rotate_threshold) use_dopri = true;
        }
        if (use_dopri) {
            Status err_st = Status::MaxIters;
            const OdeOutcome oc = ode_attempt(true, ode_s, 1.0, it, err_st);
            ++ode_used;
            if (oc == OdeOutcome::Budget) break;
            if (oc == OdeOutcome::EvalError) return err_st;
            if (oc == OdeOutcome::Accepted) {
                hist.reset(h_, g_);
                ++stats_.restarts;
                res = rms_diff(f_, h_);
            } else {
                ++stagnant_;
            }
        } else {
            std::vector<double> hc;
            const AndStep as = build_anderson_step(hist, cfg_.anderson_memory,
                                                   cfg_.anderson_regularization, hc);
            if (as == AndStep::Budget) break;
            bool used_banach = false;
            if (as == AndStep::Fallback) {
                ++stats_.fallbacks;
                used_banach = true;
                if (!make_picard_candidate(cfg_.damping, hc)) break;
            }
            std::vector<double> fc;
            EvalStatus es = evaluate(hc, fc);
            if (es == EvalStatus::Budget) break;
            if (es != EvalStatus::Ok) return eval_failure_status();
            double res_new = rms_diff(fc, hc);
            if (!used_banach && res_new > (1.0 + kGuardImprove) * res) {
                ++stats_.rejected_steps;
                ++stats_.rollbacks;
                ++stats_.fallbacks;
                if (!make_picard_candidate(cfg_.damping, hc)) break;
                es = evaluate(hc, fc);
                if (es == EvalStatus::Budget) break;
                if (es != EvalStatus::Ok) return eval_failure_status();
                res_new = rms_diff(fc, hc);
                hist.reset(h_, g_);
                ++stats_.restarts;
                used_banach = true;
            }
            accept_iterate(hc, fc, res_new, it);
            hist.push(h_, g_, cfg_.anderson_memory);
            ++stats_.accepted_steps;
            if (used_banach) {
                ++stats_.banach_steps;
            } else {
                ++stats_.anderson_steps;
            }
            res = res_new;
        }
        if (converged_) return Status::Converged;
        if (diverged_) return Status::Diverged;
        if (stagnant_ >= cfg_.stall_window) break;
    }
    return decide_status();
}

Status Run::run_random() {
    uint64_t state = cfg_.seed ^ 0x9e3779b97f4a7c15ULL;
    if (state == 0) state = 0x9e3779b97f4a7c15ULL;
    auto next_u = [&state]() -> double {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    };
    const double sqrt_dim = std::sqrt(static_cast<double>(dim_));
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        if (!affordable(1, 4 * static_cast<int64_t>(dim_))) {
            budget_exhausted_ = true;
            break;
        }
        if (!charge_work(4 * static_cast<int64_t>(dim_))) break;
        const double scale =
            cfg_.random_step_scale * (1.0 + l2_norm(best_h_) / sqrt_dim);
        std::vector<double> hc(static_cast<size_t>(dim_));
        for (int32_t i = 0; i < dim_; ++i) {
            hc[static_cast<size_t>(i)] =
                best_h_[static_cast<size_t>(i)] + scale * (2.0 * next_u() - 1.0);
        }
        std::vector<double> fc;
        const EvalStatus es = evaluate(hc, fc);
        if (es == EvalStatus::Budget) break;
        if (es != EvalStatus::Ok) return eval_failure_status();
        const double res_new = rms_diff(fc, hc);
        ++stats_.random_steps;
        iters_ = it;
        if (finite(res_new) && res_new < best_res_) {
            accept_iterate(hc, fc, res_new, it);
            ++stats_.accepted_steps;
        } else {
            ++stats_.rejected_steps;
        }
        if (converged_) return Status::Converged;
        if (diverged_) return Status::Diverged;
    }
    stagnant_ = 0;
    return decide_status();
}

Result Run::finish(Status status) {
    Result r;
    r.mode = cfg_.mode;
    r.config = cfg_;
    if (pre_failed_) {
        r.status = pre_;
        r.stats = stats_;
        r.stats.evaluations = evals_;
        r.stats.work_units = work_;
        r.stats.iterations = iters_;
        r.stats.initial_residual = std::numeric_limits<double>::quiet_NaN();
        r.stats.final_residual = std::numeric_limits<double>::quiet_NaN();
        r.stats.best_residual = std::numeric_limits<double>::quiet_NaN();
        r.stats.convergence_rate = std::numeric_limits<double>::quiet_NaN();
        r.stats.budget_exhausted = budget_exhausted_;
        r.h.clear();
    } else {
        Status st = status;
        if (st == Status::Converged &&
            !(finite(best_res_) && best_res_ <= cfg_.tol)) {
            st = Status::MaxIters;
        }
        r.status = st;
        r.h = best_h_;
        r.rolled_back = finite(last_res_) && best_res_ < last_res_;
        r.stats = stats_;
        r.stats.evaluations = evals_;
        r.stats.work_units = work_;
        r.stats.iterations = iters_;
        r.stats.initial_residual = initial_res_;
        r.stats.final_residual = best_res_;
        r.stats.best_residual = best_res_;
        r.stats.budget_exhausted = budget_exhausted_;
        if (initial_res_ > 0.0 && best_res_ > 0.0 && iters_ > 0) {
            r.stats.convergence_rate =
                std::exp(std::log(best_res_ / initial_res_) / static_cast<double>(iters_));
        } else {
            r.stats.convergence_rate = 0.0;
        }
    }
    r.certificate_sha256 = certificate_sha256(r);
    r.stats.certificate_valid = verify_certificate(r);
    return r;
}

Result Run::execute() {
    if (pre_failed_) return finish(pre_);
    if (converged_) return finish(Status::Converged);
    Status st = Status::MaxIters;
    switch (cfg_.mode) {
        case Mode::Banach: st = run_banach(false); break;
        case Mode::FixedCount: st = run_banach(true); break;
        case Mode::HeunRk2: st = run_heun(); break;
        case Mode::Anderson: st = run_anderson_variant(false, false); break;
        case Mode::Nesterov: st = run_nesterov(false); break;
        case Mode::Rk4Dopri: st = run_ode(true, false); break;
        case Mode::Rk23: st = run_ode(false, false); break;
        case Mode::ZeroControl: break;
        case Mode::RandomControl: st = run_random(); break;
        case Mode::HybridAdaptive: st = run_hybrid(); break;
        case Mode::RestartedAnderson: st = run_anderson_variant(true, false); break;
        case Mode::AdaptiveNesterov: st = run_nesterov(true); break;
        case Mode::ScheduledAnderson: st = run_anderson_variant(false, true); break;
        case Mode::DopriAnderson: st = run_dopri_anderson(); break;
        case Mode::DopriTolSchedule: st = run_ode(true, true); break;
        default: st = Status::NoDataInvalidConfig; break;
    }
    return finish(st);
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "Classical CPU fixed-point/ODE loop solver R&D (phase 2); no quantum algorithm or speedup is claimed.";
}

const char * mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Banach: return "banach";
        case Mode::FixedCount: return "fixed-count";
        case Mode::HeunRk2: return "heun-rk2";
        case Mode::Anderson: return "anderson";
        case Mode::Nesterov: return "nesterov";
        case Mode::Rk4Dopri: return "rk4-dopri";
        case Mode::ZeroControl: return "zero-control";
        case Mode::RandomControl: return "random-control";
        case Mode::HybridAdaptive: return "hybrid-adaptive";
        case Mode::RestartedAnderson: return "restarted-anderson";
        case Mode::AdaptiveNesterov: return "adaptive-nesterov";
        case Mode::ScheduledAnderson: return "scheduled-anderson";
        case Mode::DopriAnderson: return "dopri-anderson";
        case Mode::Rk23: return "rk23-bs";
        case Mode::DopriTolSchedule: return "dopri-tol-schedule";
    }
    return "unknown";
}

Config default_config(Mode mode) {
    Config c;
    c.mode = mode;
    return c;
}

Config sanitize_config(const Config & in) {
    Config c = in;
    const int32_t mi = static_cast<int32_t>(c.mode);
    if (mi < kModeMin || mi > kModeMax) c.mode = Mode::HybridAdaptive;
    c.max_iters = clamp_i32(c.max_iters, 1, kHardMaxIters);
    c.eval_budget = clamp_i64(c.eval_budget, 1, kHardMaxEvalBudget);
    c.work_budget = clamp_i64(c.work_budget, 0, static_cast<int64_t>(1e18));
    c.tol = clamp_finite(c.tol, 1e-15, 1e6, 1e-8);
    c.damping = clamp_finite(c.damping, 0.05, 1.0, 1.0);
    c.anderson_memory = clamp_i32(c.anderson_memory, kMinAndersonMemory, kMaxAndersonMemory);
    c.anderson_regularization = clamp_finite(c.anderson_regularization, 0.0, 1e-2, 1e-12);
    c.trust_region = clamp_finite(c.trust_region, 1e-6, 1e6, 64.0);
    c.momentum = clamp_finite(c.momentum, 0.0, 0.95, 0.5);
    c.min_step = clamp_finite(c.min_step, 1e-12, 1.0, 1e-6);
    c.max_step = clamp_finite(c.max_step, c.min_step, 1e4, 8.0);
    if (c.max_step < c.min_step) std::swap(c.min_step, c.max_step);
    c.step_scale = clamp_finite(c.step_scale, c.min_step, c.max_step, 1.0);
    c.rtol = clamp_finite(c.rtol, 0.0, 1.0, 1e-9);
    c.atol = clamp_finite(c.atol, 0.0, 1.0, 1e-12);
    if (c.rtol == 0.0 && c.atol == 0.0) {
        c.rtol = 1e-9;
        c.atol = 1e-12;
    }
    c.stall_window = clamp_i32(c.stall_window, 2, 64);
    c.divergence_limit = clamp_finite(c.divergence_limit, 1.0, 1e18, 1e6);
    c.restart_period = clamp_i32(c.restart_period, 1, 1024);
    c.relax_min = clamp_finite(c.relax_min, 1e-6, 1.0, 0.05);
    c.relax_max = clamp_finite(c.relax_max, c.relax_min, 1.0, 1.0);
    c.backtrack_factor = clamp_finite(c.backtrack_factor, 0.05, 0.99, 0.5);
    c.grow_factor = clamp_finite(c.grow_factor, 1.0, 10.0, 1.25);
    c.rotate_threshold = clamp_finite(c.rotate_threshold, -1.0, 1.0, -0.2);
    c.stiff_ratio = clamp_finite(c.stiff_ratio, 0.0, 1e6, 0.8);
    c.ode_max_attempts = clamp_i32(c.ode_max_attempts, 0, 1024);
    if (c.hybrid_ode_kind != 0 && c.hybrid_ode_kind != 1) c.hybrid_ode_kind = 0;
    c.tol_schedule_initial_scale =
        clamp_finite(c.tol_schedule_initial_scale, 1.0, 1e9, 64.0);
    c.random_step_scale = clamp_finite(c.random_step_scale, 1e-12, 1e6, 0.5);
    return c;
}

bool config_valid(const Config & c) noexcept {
    const int32_t mi = static_cast<int32_t>(c.mode);
    if (mi < kModeMin || mi > kModeMax) return false;
    if (c.max_iters < 1 || c.max_iters > kHardMaxIters) return false;
    if (c.eval_budget < 1 || c.eval_budget > kHardMaxEvalBudget) return false;
    if (c.work_budget < 0) return false;
    if (!finite(c.tol) || c.tol <= 0.0) return false;
    if (!finite(c.damping) || c.damping <= 0.0 || c.damping > 1.0) return false;
    if (c.anderson_memory < kMinAndersonMemory || c.anderson_memory > kMaxAndersonMemory) {
        return false;
    }
    if (!finite(c.anderson_regularization) || c.anderson_regularization < 0.0) return false;
    if (!finite(c.trust_region) || c.trust_region <= 0.0) return false;
    if (!finite(c.momentum) || c.momentum < 0.0 || c.momentum >= 1.0) return false;
    if (!finite(c.step_scale) || !finite(c.min_step) || !finite(c.max_step)) return false;
    if (c.min_step <= 0.0 || c.max_step < c.min_step || c.step_scale <= 0.0) return false;
    if (!finite(c.rtol) || !finite(c.atol) || c.rtol < 0.0 || c.atol < 0.0) return false;
    if (c.rtol == 0.0 && c.atol == 0.0) return false;
    if (c.stall_window < 2) return false;
    if (!finite(c.divergence_limit) || c.divergence_limit < 1.0) return false;
    if (c.restart_period < 1) return false;
    if (!finite(c.relax_min) || !finite(c.relax_max) || c.relax_min <= 0.0 ||
        c.relax_min > c.relax_max || c.relax_max > 1.0) {
        return false;
    }
    if (!finite(c.backtrack_factor) || c.backtrack_factor <= 0.0 || c.backtrack_factor >= 1.0) {
        return false;
    }
    if (!finite(c.grow_factor) || c.grow_factor < 1.0) return false;
    if (!finite(c.rotate_threshold) || c.rotate_threshold < -1.0 || c.rotate_threshold > 1.0) {
        return false;
    }
    if (!finite(c.stiff_ratio) || c.stiff_ratio < 0.0) return false;
    if (c.ode_max_attempts < 0) return false;
    if (c.hybrid_ode_kind != 0 && c.hybrid_ode_kind != 1) return false;
    if (!finite(c.tol_schedule_initial_scale) || c.tol_schedule_initial_scale < 1.0) return false;
    if (!finite(c.random_step_scale) || c.random_step_scale <= 0.0) return false;
    return true;
}

const char * config_reason(const Config & c) noexcept {
    if (config_valid(c)) return "OK";
    const int32_t mi = static_cast<int32_t>(c.mode);
    if (mi < kModeMin || mi > kModeMax) return "NODATA:mode-out-of-range";
    if (c.max_iters < 1 || c.max_iters > kHardMaxIters) return "NODATA:max-iters-out-of-range";
    if (c.eval_budget < 1 || c.eval_budget > kHardMaxEvalBudget) {
        return "NODATA:eval-budget-out-of-range";
    }
    if (c.work_budget < 0) return "NODATA:work-budget-out-of-range";
    if (!finite(c.tol) || c.tol <= 0.0) return "NODATA:tol-out-of-range";
    if (!finite(c.damping) || c.damping <= 0.0 || c.damping > 1.0) {
        return "NODATA:damping-out-of-range";
    }
    if (c.anderson_memory < kMinAndersonMemory || c.anderson_memory > kMaxAndersonMemory) {
        return "NODATA:anderson-memory-out-of-range";
    }
    if (!finite(c.anderson_regularization) || c.anderson_regularization < 0.0) {
        return "NODATA:anderson-regularization-out-of-range";
    }
    if (!finite(c.trust_region) || c.trust_region <= 0.0) return "NODATA:trust-region-out-of-range";
    if (!finite(c.momentum) || c.momentum < 0.0 || c.momentum >= 1.0) {
        return "NODATA:momentum-out-of-range";
    }
    if (!finite(c.step_scale) || !finite(c.min_step) || !finite(c.max_step) ||
        c.min_step <= 0.0 || c.max_step < c.min_step || c.step_scale <= 0.0) {
        return "NODATA:step-out-of-range";
    }
    if (!finite(c.rtol) || !finite(c.atol) || c.rtol < 0.0 || c.atol < 0.0 ||
        (c.rtol == 0.0 && c.atol == 0.0)) {
        return "NODATA:ode-tolerance-out-of-range";
    }
    if (c.stall_window < 2) return "NODATA:stall-window-out-of-range";
    if (!finite(c.divergence_limit) || c.divergence_limit < 1.0) {
        return "NODATA:divergence-limit-out-of-range";
    }
    if (c.restart_period < 1) return "NODATA:restart-period-out-of-range";
    if (!finite(c.relax_min) || !finite(c.relax_max) || c.relax_min <= 0.0 ||
        c.relax_min > c.relax_max || c.relax_max > 1.0) {
        return "NODATA:relaxation-out-of-range";
    }
    if (!finite(c.backtrack_factor) || c.backtrack_factor <= 0.0 || c.backtrack_factor >= 1.0) {
        return "NODATA:backtrack-factor-out-of-range";
    }
    if (!finite(c.grow_factor) || c.grow_factor < 1.0) return "NODATA:grow-factor-out-of-range";
    if (!finite(c.rotate_threshold) || c.rotate_threshold < -1.0 || c.rotate_threshold > 1.0) {
        return "NODATA:rotate-threshold-out-of-range";
    }
    if (!finite(c.stiff_ratio) || c.stiff_ratio < 0.0) return "NODATA:stiff-ratio-out-of-range";
    if (c.ode_max_attempts < 0) return "NODATA:ode-max-attempts-out-of-range";
    if (c.hybrid_ode_kind != 0 && c.hybrid_ode_kind != 1) {
        return "NODATA:hybrid-ode-kind-out-of-range";
    }
    if (!finite(c.tol_schedule_initial_scale) || c.tol_schedule_initial_scale < 1.0) {
        return "NODATA:tol-schedule-scale-out-of-range";
    }
    if (!finite(c.random_step_scale) || c.random_step_scale <= 0.0) {
        return "NODATA:random-step-scale-out-of-range";
    }
    return "NODATA:invalid-config";
}

std::string certificate_sha256(const Result & result) {
    const std::string canonical = canonical_receipt(result);
    return implicit_loop::sha256_hex(canonical);
}

bool verify_certificate(const Result & result) noexcept {
    try {
        const std::string & hex = result.certificate_sha256;
        if (hex.size() != 64) return false;
        for (char ch : hex) {
            const bool digit = ch >= '0' && ch <= '9';
            const bool lower = ch >= 'a' && ch <= 'f';
            if (!digit && !lower) return false;
        }
        return certificate_sha256(result) == hex;
    } catch (...) {
        return false;
    }
}

Result solve_vector(const Problem & problem, const double * h0, const Config & cfg) {
    Run run(problem, cfg, h0);
    return run.execute();
}

namespace {

struct ScalarCtx {
    double (*f)(double, void *) = nullptr;
    void * ctx = nullptr;
};

int32_t scalar_eval(const double * h, double * out, int32_t dim, void * ctx) {
    if (dim != 1 || h == nullptr || out == nullptr || ctx == nullptr) return -1;
    const ScalarCtx * sc = static_cast<const ScalarCtx *>(ctx);
    if (sc->f == nullptr) return -1;
    out[0] = sc->f(h[0], sc->ctx);
    return 0;
}

} // namespace

Result solve_scalar(double (*f)(double, void *), void * ctx, double h0, const Config & cfg) {
    if (f == nullptr) {
        const Problem empty;
        return solve_vector(empty, nullptr, cfg);
    }
    ScalarCtx sc;
    sc.f = f;
    sc.ctx = ctx;
    Problem p;
    p.dim = 1;
    p.eval = scalar_eval;
    p.ctx = &sc;
    return solve_vector(p, &h0, cfg);
}

} // namespace implicit_loop_p2
} // namespace cyber_llama
