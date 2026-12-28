// Clean-room deterministic implicit-depth / equilibrium loop solver prototype.
// Classical CPU arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/implicit_loop_solver.hpp for the contract.

#include "cyber_llama/implicit_loop_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace implicit_loop {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kGuardImprove = 1e-3;
constexpr double kHardMaxNorm = 1e12;
constexpr double kPivotFloor = 1e-14;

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

double rms_range(const std::vector<double> & v, int32_t first, int32_t count) noexcept {
    if (count <= 0) return 0.0;
    double s = 0.0;
    for (int32_t i = 0; i < count; ++i) {
        const double d = v[static_cast<size_t>(first + i)];
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(count));
}

bool all_finite(const std::vector<double> & v) noexcept {
    for (double x : v) {
        if (!finite(x)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Deterministic SHA-256 (standalone; no external dependency).
// ---------------------------------------------------------------------------

constexpr uint32_t kShaK[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kShaK[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

std::string sha256_bytes(const void * data, size_t len) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t off = 0;
    while (len - off >= 64) {
        sha256_compress(state, p + off);
        off += 64;
    }
    const size_t rem = len - off;
    uint8_t block[64];
    std::memset(block, 0, sizeof(block));
    if (rem > 0) std::memcpy(block, p + off, rem);
    block[rem] = 0x80u;
    if (rem >= 56) {
        sha256_compress(state, block);
        std::memset(block, 0, sizeof(block));
    }
    const uint64_t bits = static_cast<uint64_t>(len) * 8u;
    for (int i = 0; i < 8; ++i) {
        block[63 - i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xffu);
    }
    sha256_compress(state, block);

    static const char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 4; ++j) {
            const uint8_t byte = static_cast<uint8_t>((state[i] >> (24 - 8 * j)) & 0xffu);
            out[static_cast<size_t>(i * 8 + j * 2)] = hex[byte >> 4];
            out[static_cast<size_t>(i * 8 + j * 2 + 1)] = hex[byte & 0x0fu];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Canonical receipt
// ---------------------------------------------------------------------------

void append_double(std::ostringstream & os, double v) {
    os << std::setprecision(17) << v;
}

std::string canonical_receipt(const Result & r) {
    std::ostringstream os;
    os << "ILR" << kReceiptVersion;
    os << "|mode=" << static_cast<int32_t>(r.mode);
    os << "|status=" << static_cast<int32_t>(r.status);
    os << "|dim=" << r.h.size();
    os << "|rolled=" << (r.rolled_back ? 1 : 0);
    os << "|evals=" << r.stats.evaluations;
    os << "|iters=" << r.stats.iterations;
    os << "|acc=" << r.stats.accepted_steps;
    os << "|rej=" << r.stats.rejected_steps;
    os << "|fb=" << r.stats.fallback_count;
    os << "|early=" << r.stats.token_early_exits;
    os << "|init=";
    append_double(os, r.stats.initial_residual);
    os << "|final=";
    append_double(os, r.stats.final_residual);
    os << "|best=";
    append_double(os, r.stats.best_residual);
    os << "|rate=";
    append_double(os, r.stats.convergence_rate);
    os << "|h=" << sha256_bytes(r.h.empty() ? nullptr : r.h.data(),
                               r.h.size() * sizeof(double));
    os << "|cfg=" << static_cast<int32_t>(r.config.mode) << ',' << r.config.max_iters
       << ',' << r.config.min_iters << ',';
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
    os << ',' << (r.config.per_token_halt ? 1 : 0) << ',';
    append_double(os, r.config.token_tol_scale);
    os << ',' << r.config.stall_window << ',';
    append_double(os, r.config.divergence_limit);
    for (size_t i = 0; i < r.tokens.size(); ++i) {
        const TokenCertificate & t = r.tokens[i];
        os << "|t=" << t.token << ':' << t.first_element << ':' << t.elements << ':'
           << t.iterations << ':';
        append_double(os, t.final_residual);
        os << ':' << (t.converged ? 1 : 0) << ':' << static_cast<int32_t>(t.status);
    }
    return os.str();
}

// ---------------------------------------------------------------------------
// Token layout and shared bookkeeping
// ---------------------------------------------------------------------------

struct TokenLayout {
    int32_t n_tokens = 0;
    std::vector<int32_t> first;
    std::vector<int32_t> count;
};

struct Book {
    const Config * cfg = nullptr;
    const TokenLayout * layout = nullptr;
    Stats stats;
    std::vector<double> best_h;
    std::vector<double> best_resid;
    double best_res = kInf;
    double initial_res = 0.0;
    double last_res = kInf;
    int32_t stagnant = 0;
    bool diverged = false;
    std::vector<uint8_t> done;
    std::vector<int32_t> done_iter;

    void init(const Config & c, const TokenLayout & l, const std::vector<double> & h,
              const std::vector<double> & f, double res) {
        cfg = &c;
        layout = &l;
        initial_res = res;
        best_res = res;
        last_res = res;
        best_h = h;
        best_resid.resize(f.size());
        for (size_t i = 0; i < f.size(); ++i) best_resid[i] = f[i] - h[i];
        done.assign(static_cast<size_t>(l.n_tokens), 0);
        done_iter.assign(static_cast<size_t>(l.n_tokens), -1);
        stats.initial_residual = res;
        stats.best_residual = res;
    }

    void note(const std::vector<double> & h, const std::vector<double> & f, double res) {
        last_res = res;
        if (finite(res) && res < best_res) {
            best_res = res;
            best_h = h;
            best_resid.resize(f.size());
            for (size_t i = 0; i < f.size(); ++i) best_resid[i] = f[i] - h[i];
            stagnant = 0;
            stats.best_residual = res;
        } else {
            ++stagnant;
        }
        if (!finite(res) ||
            res > cfg->divergence_limit * std::max(initial_res, 1.0)) {
            diverged = true;
        }
        const double h_norm = l2_norm(h);
        if (!finite(h_norm) || h_norm > kHardMaxNorm) diverged = true;
    }

    bool all_done() const {
        for (uint8_t d : done) {
            if (d == 0) return false;
        }
        return true;
    }

    bool should_stop() const {
        return diverged || stagnant >= cfg->stall_window;
    }

    void token_update(const std::vector<double> & h, const std::vector<double> & f,
                      int32_t iter) {
        const double tol = cfg->tol * cfg->token_tol_scale;
        for (int32_t t = 0; t < layout->n_tokens; ++t) {
            if (done[static_cast<size_t>(t)] != 0) continue;
            const int32_t first = layout->first[static_cast<size_t>(t)];
            const int32_t count = layout->count[static_cast<size_t>(t)];
            double acc = 0.0;
            for (int32_t j = 0; j < count; ++j) {
                const size_t i = static_cast<size_t>(first + j);
                const double d = f[i] - h[i];
                acc += d * d;
            }
            const double r = std::sqrt(acc / static_cast<double>(count));
            if (finite(r) && r <= tol) {
                done[static_cast<size_t>(t)] = 1;
                done_iter[static_cast<size_t>(t)] = iter;
                ++stats.token_early_exits;
            }
        }
    }

    void apply_mask(std::vector<double> & candidate, const std::vector<double> & base) const {
        for (int32_t t = 0; t < layout->n_tokens; ++t) {
            if (done[static_cast<size_t>(t)] == 0) continue;
            for (int32_t j = 0; j < layout->count[static_cast<size_t>(t)]; ++j) {
                const size_t i = static_cast<size_t>(layout->first[static_cast<size_t>(t)] + j);
                candidate[i] = base[i];
            }
        }
    }
};

// Anderson least squares: min_gamma || f_k - dF gamma || with
// (dF^T dF + lambda I) gamma = dF^T f_k, solved by partial-pivot elimination.
bool solve_anderson_system(const std::vector<std::vector<double>> & fs, int32_t mk,
                           const Config & cfg, std::vector<double> & gamma) {
    if (mk <= 0) return false;
    const int32_t last = static_cast<int32_t>(fs.size()) - 1;
    const int32_t n = static_cast<int32_t>(fs.back().size());
    std::vector<std::vector<double>> a(static_cast<size_t>(mk),
                                      std::vector<double>(static_cast<size_t>(mk), 0.0));
    std::vector<double> b(static_cast<size_t>(mk), 0.0);
    double trace = 0.0;
    for (int32_t j = 0; j < mk; ++j) {
        for (int32_t k = 0; k < mk; ++k) {
            double s = 0.0;
            for (int32_t i = 0; i < n; ++i) {
                const double dfj = fs[static_cast<size_t>(last - j)][static_cast<size_t>(i)] -
                                   fs[static_cast<size_t>(last - j - 1)][static_cast<size_t>(i)];
                const double dfk = fs[static_cast<size_t>(last - k)][static_cast<size_t>(i)] -
                                   fs[static_cast<size_t>(last - k - 1)][static_cast<size_t>(i)];
                s += dfj * dfk;
            }
            a[static_cast<size_t>(j)][static_cast<size_t>(k)] = s;
        }
        double s = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            const double dfj = fs[static_cast<size_t>(last - j)][static_cast<size_t>(i)] -
                               fs[static_cast<size_t>(last - j - 1)][static_cast<size_t>(i)];
            s += dfj * fs[static_cast<size_t>(last)][static_cast<size_t>(i)];
        }
        b[static_cast<size_t>(j)] = s;
        trace += a[static_cast<size_t>(j)][static_cast<size_t>(j)];
    }
    const double scale = 1.0 + trace / static_cast<double>(mk);
    const double lambda = std::max(0.0, cfg.anderson_regularization) * scale;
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
    const Problem & p_;
    Config cfg_;
    TokenLayout layout_;
    Book book_;
    std::vector<double> h_;
    std::vector<double> f_;
    int64_t evals_ = 0;
    int32_t iters_ = 0;
    Status pre_ = Status::Converged;
    bool pre_failed_ = false;
    bool op_error_ = false;
    bool nonfinite_ = false;

    bool eval(const std::vector<double> & in, std::vector<double> & out);
    Status eval_failure_status() const;
    Status decide_status() const;
    bool converged(int32_t it) const { return book_.all_done() && it >= cfg_.min_iters; }
    void zero_done(std::vector<double> & v) const;

    Status run_banach(bool fixed_count);
    Status run_anderson();
    Status run_nesterov();
    Status run_ode(bool dormand_prince);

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
    if (p.token_of_element != nullptr) {
        if (p.n_tokens <= 0 || p.n_tokens > p.dim) {
            pre_failed_ = true;
            pre_ = Status::NoDataInvalidConfig;
            return;
        }
        layout_.n_tokens = p.n_tokens;
        layout_.first.assign(static_cast<size_t>(p.n_tokens), -1);
        layout_.count.assign(static_cast<size_t>(p.n_tokens), 0);
        for (int32_t i = 0; i < p.dim; ++i) {
            const int32_t t = p.token_of_element[i];
            if (t < 0 || t >= p.n_tokens) {
                pre_failed_ = true;
                pre_ = Status::NoDataInvalidConfig;
                return;
            }
            const size_t ti = static_cast<size_t>(t);
            if (layout_.first[ti] < 0) layout_.first[ti] = i;
            // Require contiguous token blocks so a token is an element range.
            if (i != layout_.first[ti] + layout_.count[ti]) {
                pre_failed_ = true;
                pre_ = Status::NoDataInvalidConfig;
                return;
            }
            layout_.count[ti] += 1;
        }
        for (int32_t t = 0; t < p.n_tokens; ++t) {
            if (layout_.count[static_cast<size_t>(t)] == 0) {
                pre_failed_ = true;
                pre_ = Status::NoDataInvalidConfig;
                return;
            }
        }
    } else {
        layout_.n_tokens = 1;
        layout_.first.assign(1, 0);
        layout_.count.assign(1, p.dim);
    }
    if (!cfg_.per_token_halt) {
        layout_.n_tokens = 1;
        layout_.first.assign(1, 0);
        layout_.count.assign(1, p.dim);
    }
    h_.assign(h0, h0 + p.dim);
    if (!all_finite(h_)) {
        pre_failed_ = true;
        pre_ = Status::NoDataNonFinite;
        return;
    }
    if (!eval(h_, f_)) {
        pre_failed_ = true;
        pre_ = eval_failure_status();
        return;
    }
    const double res = rms_diff(f_, h_);
    book_.init(cfg_, layout_, h_, f_, res);
    book_.token_update(h_, f_, 0);
}

bool Run::eval(const std::vector<double> & in, std::vector<double> & out) {
    out.assign(in.size(), 0.0);
    const int32_t rc = p_.eval(in.data(), out.data(), p_.dim, p_.ctx);
    ++evals_;
    if (rc != 0) {
        if (!all_finite(out)) {
            nonfinite_ = true;
        } else {
            op_error_ = true;
        }
        return false;
    }
    if (!all_finite(out)) {
        nonfinite_ = true;
        return false;
    }
    return true;
}

Status Run::eval_failure_status() const {
    if (nonfinite_) return Status::NoDataNonFinite;
    return Status::NoDataOperatorError;
}

Status Run::decide_status() const {
    if (book_.all_done()) return Status::Converged;
    if (book_.diverged) return Status::Diverged;
    if (book_.stagnant >= cfg_.stall_window) {
        // No progress and the residual grew well past the initial scale:
        // report divergence rather than a neutral stall.
        if (book_.last_res > 2.0 * std::max(book_.initial_res, book_.best_res)) {
            return Status::Diverged;
        }
        return Status::Stalled;
    }
    return Status::MaxIters;
}

void Run::zero_done(std::vector<double> & v) const {
    for (int32_t t = 0; t < layout_.n_tokens; ++t) {
        if (book_.done[static_cast<size_t>(t)] == 0) continue;
        for (int32_t j = 0; j < layout_.count[static_cast<size_t>(t)]; ++j) {
            v[static_cast<size_t>(layout_.first[static_cast<size_t>(t)] + j)] = 0.0;
        }
    }
}

Status Run::run_banach(bool fixed_count) {
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        iters_ = it;
        std::vector<double> h_new(h_.size());
        for (size_t i = 0; i < h_.size(); ++i) {
            h_new[i] = h_[i] + cfg_.damping * (f_[i] - h_[i]);
        }
        book_.apply_mask(h_new, h_);
        std::vector<double> f_new;
        if (!eval(h_new, f_new)) return eval_failure_status();
        h_.swap(h_new);
        f_.swap(f_new);
        const double res = rms_diff(f_, h_);
        book_.note(h_, f_, res);
        book_.token_update(h_, f_, it);
        ++book_.stats.accepted_steps;
        if (!fixed_count) {
            if (converged(it)) return Status::Converged;
            if (book_.should_stop()) break;
        } else if (book_.diverged) {
            break;
        }
    }
    return decide_status();
}

Status Run::run_anderson() {
    const int32_t m = cfg_.anderson_memory;
    const double beta = cfg_.damping;
    std::vector<std::vector<double>> hs;
    std::vector<std::vector<double>> fs;
    std::vector<double> resid(h_.size());
    for (size_t i = 0; i < h_.size(); ++i) resid[i] = f_[i] - h_[i];
    hs.push_back(h_);
    fs.push_back(resid);
    double res = rms_diff(f_, h_);
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        iters_ = it;
        bool banach = true;
        std::vector<double> step(h_.size(), 0.0);
        if (hs.size() >= 2) {
            const int32_t mk = std::min<int32_t>(m, static_cast<int32_t>(hs.size()) - 1);
            std::vector<double> gamma;
            if (solve_anderson_system(fs, mk, cfg_, gamma)) {
                const int32_t last = static_cast<int32_t>(hs.size()) - 1;
                for (size_t i = 0; i < h_.size(); ++i) {
                    step[i] = beta * (f_[i] - h_[i]);
                }
                for (int32_t j = 0; j < mk; ++j) {
                    const double g = gamma[static_cast<size_t>(j)];
                    for (size_t i = 0; i < h_.size(); ++i) {
                        const double dx = hs[static_cast<size_t>(last - j)][i] -
                                          hs[static_cast<size_t>(last - j - 1)][i];
                        const double df = fs[static_cast<size_t>(last - j)][i] -
                                          fs[static_cast<size_t>(last - j - 1)][i];
                        step[i] -= g * (dx + beta * df);
                    }
                }
                bool ok = true;
                for (double v : step) {
                    if (!finite(v)) {
                        ok = false;
                        break;
                    }
                }
                if (ok && l2_norm(step) <= cfg_.trust_region * (1.0 + l2_norm(h_))) {
                    banach = false;
                }
            }
            if (banach) ++book_.stats.fallback_count;
        }
        if (banach) {
            for (size_t i = 0; i < h_.size(); ++i) step[i] = beta * (f_[i] - h_[i]);
        }
        std::vector<double> h_new(h_.size());
        for (size_t i = 0; i < h_.size(); ++i) h_new[i] = h_[i] + step[i];
        book_.apply_mask(h_new, h_);
        std::vector<double> f_new;
        if (!eval(h_new, f_new)) return eval_failure_status();
        double res_new = rms_diff(f_new, h_new);
        if (!banach && res_new > (1.0 + kGuardImprove) * res) {
            // A posteriori safeguard: reject the Anderson step and fall back to
            // an explicit damped Banach step from the previous iterate.
            ++book_.stats.fallback_count;
            ++book_.stats.rejected_steps;
            std::vector<double> h_b(h_.size());
            for (size_t i = 0; i < h_.size(); ++i) h_b[i] = h_[i] + beta * f_[i];
            book_.apply_mask(h_b, h_);
            std::vector<double> f_b;
            if (!eval(h_b, f_b)) return eval_failure_status();
            h_new.swap(h_b);
            f_new.swap(f_b);
            res_new = rms_diff(f_new, h_new);
            hs.clear();
            fs.clear();
        }
        h_.swap(h_new);
        f_.swap(f_new);
        res = res_new;
        book_.note(h_, f_, res);
        book_.token_update(h_, f_, it);
        ++book_.stats.accepted_steps;
        for (size_t i = 0; i < h_.size(); ++i) resid[i] = f_[i] - h_[i];
        hs.push_back(h_);
        fs.push_back(resid);
        while (static_cast<int32_t>(hs.size()) > m + 1) {
            hs.erase(hs.begin());
            fs.erase(fs.begin());
        }
        if (converged(it)) return Status::Converged;
        if (book_.should_stop()) break;
    }
    return decide_status();
}

Status Run::run_nesterov() {
    const double beta = cfg_.damping;
    std::vector<double> h_prev = h_;
    double res = rms_diff(f_, h_);
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        iters_ = it;
        const double mu_sched =
            cfg_.momentum * static_cast<double>(it) / static_cast<double>(it + 3);
        const double mu = std::min(cfg_.momentum, mu_sched);
        std::vector<double> delta(h_.size());
        for (size_t i = 0; i < h_.size(); ++i) {
            const double mom = mu * (h_[i] - h_prev[i]);
            delta[i] = beta * (f_[i] - h_[i]) + mom;
        }
        const double max_delta = cfg_.trust_region * (1.0 + l2_norm(h_));
        const double delta_norm = l2_norm(delta);
        double scale = 1.0;
        if (delta_norm > max_delta) {
            scale = max_delta / delta_norm;
            ++book_.stats.fallback_count;
        }
        std::vector<double> h_new(h_.size());
        for (size_t i = 0; i < h_.size(); ++i) h_new[i] = h_[i] + scale * delta[i];
        book_.apply_mask(h_new, h_);
        std::vector<double> f_new;
        if (!eval(h_new, f_new)) return eval_failure_status();
        const double res_new = rms_diff(f_new, h_new);
        h_prev.swap(h_);
        h_.swap(h_new);
        f_.swap(f_new);
        ++book_.stats.accepted_steps;
        if (res_new > (1.0 + kGuardImprove) * res && mu > 0.0) {
            h_prev = h_; // adaptive momentum restart
            ++book_.stats.fallback_count;
        }
        res = res_new;
        book_.note(h_, f_, res);
        book_.token_update(h_, f_, it);
        if (converged(it)) return Status::Converged;
        if (book_.should_stop()) break;
    }
    return decide_status();
}

Status Run::run_ode(bool dormand_prince) {
    double s = std::min(std::max(cfg_.step_scale, cfg_.min_step), cfg_.max_step);
    std::vector<double> k1(h_.size());
    for (size_t i = 0; i < h_.size(); ++i) k1[i] = f_[i] - h_[i];
    zero_done(k1);
    for (int32_t it = 1; it <= cfg_.max_iters; ++it) {
        iters_ = it;
        if (!dormand_prince) {
            // Explicit midpoint RK2 (Heun form), 2 evaluations per step.
            std::vector<double> h2(h_.size());
            for (size_t i = 0; i < h_.size(); ++i) h2[i] = h_[i] + s * k1[i];
            std::vector<double> f2;
            if (!eval(h2, f2)) return eval_failure_status();
            std::vector<double> k2(h_.size());
            for (size_t i = 0; i < h_.size(); ++i) k2[i] = f2[i] - h2[i];
            zero_done(k2);
            std::vector<double> h_new(h_.size());
            for (size_t i = 0; i < h_.size(); ++i) {
                h_new[i] = h_[i] + 0.5 * s * (k1[i] + k2[i]);
            }
            book_.apply_mask(h_new, h_);
            std::vector<double> f_new;
            if (!eval(h_new, f_new)) return eval_failure_status();
            h_.swap(h_new);
            f_.swap(f_new);
            for (size_t i = 0; i < h_.size(); ++i) k1[i] = f_[i] - h_[i];
            zero_done(k1);
            const double res = rms_diff(f_, h_);
            book_.note(h_, f_, res);
            book_.token_update(h_, f_, it);
            ++book_.stats.accepted_steps;
            if (converged(it)) return Status::Converged;
            if (book_.should_stop()) break;
            continue;
        }

        // Dormand-Prince 5(4) with FSAL: 6 new evaluations per attempted step.
        std::vector<std::vector<double>> k(7, std::vector<double>(h_.size(), 0.0));
        k[0] = k1;
        for (int32_t st = 1; st <= 5; ++st) {
            std::vector<double> hs(h_.size());
            for (size_t i = 0; i < h_.size(); ++i) {
                double acc = 0.0;
                for (int32_t j = 0; j < st; ++j) {
                    acc += kDopriA[st][j] * k[static_cast<size_t>(j)][i];
                }
                hs[i] = h_[i] + s * acc;
            }
            std::vector<double> fs;
            if (!eval(hs, fs)) {
                if (nonfinite_ && (book_.diverged || l2_norm(h_) > 1e6)) {
                    return Status::Diverged;
                }
                return eval_failure_status();
            }
            for (size_t i = 0; i < h_.size(); ++i) k[static_cast<size_t>(st)][i] = fs[i] - hs[i];
            zero_done(k[static_cast<size_t>(st)]);
        }

        std::vector<double> h5(h_.size(), 0.0);
        for (size_t i = 0; i < h_.size(); ++i) {
            double acc = 0.0;
            for (int32_t j = 0; j < 6; ++j) acc += kDopriB5[j] * k[static_cast<size_t>(j)][i];
            h5[i] = h_[i] + s * acc;
        }
        std::vector<double> f5;
        if (!eval(h5, f5)) {
            if (nonfinite_ && (book_.diverged || l2_norm(h_) > 1e6)) {
                return Status::Diverged;
            }
            return eval_failure_status();
        }
        for (size_t i = 0; i < h_.size(); ++i) k[6][i] = f5[i] - h5[i];
        zero_done(k[6]);

        double err_sum = 0.0;
        int32_t err_count = 0;
        for (size_t i = 0; i < h_.size(); ++i) {
            bool active = true;
            for (int32_t t = 0; t < layout_.n_tokens && active; ++t) {
                if (book_.done[static_cast<size_t>(t)] == 0) continue;
                const int32_t first = layout_.first[static_cast<size_t>(t)];
                const int32_t count = layout_.count[static_cast<size_t>(t)];
                if (static_cast<int32_t>(i) >= first && static_cast<int32_t>(i) < first + count) {
                    active = false;
                }
            }
            if (!active) continue;
            double e = 0.0;
            for (int32_t j = 0; j < 7; ++j) {
                double b5 = (j < 6) ? kDopriB5[j] : 0.0;
                e += (b5 - kDopriB4[j]) * k[static_cast<size_t>(j)][i];
            }
            e *= s;
            const double sc =
                cfg_.atol + cfg_.rtol * std::max(std::fabs(h_[i]), std::fabs(h5[i]));
            const double en = (sc > 0.0) ? e / sc : 0.0;
            err_sum += en * en;
            ++err_count;
        }
        const double err_norm =
            err_count > 0 ? std::sqrt(err_sum / static_cast<double>(err_count)) : 0.0;
        if (!finite(err_norm)) {
            if (book_.diverged || l2_norm(h_) > 1e6) return Status::Diverged;
            return Status::NoDataNonFinite;
        }
        if (err_norm <= 1.0) {
            book_.apply_mask(h5, h_);
            h_.swap(h5);
            f_.swap(f5);
            k1 = k[6];
            ++book_.stats.accepted_steps;
            const double res = rms_diff(f_, h_);
            book_.note(h_, f_, res);
            book_.token_update(h_, f_, it);
            double fac = (err_norm > 0.0) ? 0.9 * std::pow(err_norm, -0.2) : 5.0;
            fac = clamp_finite(fac, 0.2, 5.0, 1.0);
            s = clamp_finite(s * fac, cfg_.min_step, cfg_.max_step, cfg_.max_step);
            if (converged(it)) return Status::Converged;
            if (book_.should_stop()) break;
        } else {
            ++book_.stats.rejected_steps;
            double fac = 0.9 * std::pow(err_norm, -0.2);
            fac = clamp_finite(fac, 0.1, 0.5, 0.5);
            s *= fac;
            if (s < cfg_.min_step) return Status::Stalled;
        }
    }
    return decide_status();
}

Result Run::finish(Status status) {
    Result r;
    r.mode = cfg_.mode;
    r.config = cfg_;
    r.status = status;
    r.stats = book_.stats;
    r.stats.evaluations = evals_;
    r.stats.iterations = iters_;
    if (pre_failed_) {
        r.stats.initial_residual = std::numeric_limits<double>::quiet_NaN();
        r.stats.final_residual = std::numeric_limits<double>::quiet_NaN();
        r.stats.best_residual = std::numeric_limits<double>::quiet_NaN();
        r.stats.convergence_rate = std::numeric_limits<double>::quiet_NaN();
        r.h.clear();
    } else {
        const double best = book_.best_res;
        r.h = book_.best_h;
        r.rolled_back = book_.best_res < book_.last_res;
        r.stats.best_residual = best;
        r.stats.final_residual = best;
        const double init = r.stats.initial_residual;
        if (init > 0.0 && best > 0.0 && iters_ > 0) {
            r.stats.convergence_rate = std::exp(std::log(best / init) / static_cast<double>(iters_));
        } else {
            r.stats.convergence_rate = 0.0;
        }
        const double tol_t = cfg_.tol * cfg_.token_tol_scale;
        r.tokens.resize(static_cast<size_t>(layout_.n_tokens));
        for (int32_t t = 0; t < layout_.n_tokens; ++t) {
            TokenCertificate & cert = r.tokens[static_cast<size_t>(t)];
            cert.token = t;
            cert.first_element = layout_.first[static_cast<size_t>(t)];
            cert.elements = layout_.count[static_cast<size_t>(t)];
            cert.final_residual = rms_range(book_.best_resid, cert.first_element, cert.elements);
            cert.converged = finite(cert.final_residual) && cert.final_residual <= tol_t;
            if (cert.converged) {
                const int32_t di = book_.done_iter[static_cast<size_t>(t)];
                cert.iterations = (di >= 0 && di <= iters_) ? di : iters_;
                cert.status = Status::Converged;
            } else {
                cert.iterations = iters_;
                cert.status = (status == Status::Converged) ? Status::MaxIters : status;
            }
        }
    }
    r.certificate_sha256 = certificate_sha256(r);
    r.stats.certificate_valid = verify_certificate(r);
    return r;
}

Result Run::execute() {
    if (pre_failed_) return finish(pre_);
    if (book_.all_done()) return finish(Status::Converged);
    Status st = Status::MaxIters;
    switch (cfg_.mode) {
        case Mode::Anderson: st = run_anderson(); break;
        case Mode::Nesterov: st = run_nesterov(); break;
        case Mode::Rk4Dopri: st = run_ode(true); break;
        case Mode::HeunRk2: st = run_ode(false); break;
        case Mode::Banach: st = run_banach(false); break;
        case Mode::FixedCount: st = run_banach(true); break;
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
    return "Classical CPU fixed-point/ODE loop solver; no quantum algorithm or speedup is claimed.";
}

const char * mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Anderson: return "anderson";
        case Mode::Nesterov: return "nesterov";
        case Mode::Rk4Dopri: return "rk4-dopri";
        case Mode::Banach: return "banach";
        case Mode::HeunRk2: return "heun-rk2";
        case Mode::FixedCount: return "fixed-count";
    }
    return "unknown";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Converged: return "OK:converged";
        case Status::MaxIters: return "NODATA:max-iters-unconverged";
        case Status::Stalled: return "RED:stalled-rollback";
        case Status::Diverged: return "RED:diverged";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataNonFinite: return "NODATA:non-finite";
        case Status::NoDataEmpty: return "NODATA:empty";
        case Status::NoDataOperatorError: return "NODATA:operator-error";
    }
    return "NODATA:unknown-status";
}

bool status_ok(Status status) noexcept { return status == Status::Converged; }

Config default_config(Mode mode) {
    Config c;
    c.mode = mode;
    return c;
}

Config sanitize_config(const Config & in) {
    Config c = in;
    c.max_iters = clamp_i32(c.max_iters, 1, kHardMaxIters);
    c.min_iters = clamp_i32(c.min_iters, 0, c.max_iters);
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
    c.rtol = clamp_finite(c.rtol, 0.0, 1.0, 1e-6);
    c.atol = clamp_finite(c.atol, 0.0, 1.0, 1e-9);
    if (c.rtol == 0.0 && c.atol == 0.0) {
        c.rtol = 1e-6;
        c.atol = 1e-9;
    }
    c.token_tol_scale = clamp_finite(c.token_tol_scale, 1e-6, 1e6, 1.0);
    c.stall_window = clamp_i32(c.stall_window, 2, 64);
    c.divergence_limit = clamp_finite(c.divergence_limit, 1.0, 1e18, 1e6);
    return c;
}

bool config_valid(const Config & c) noexcept {
    if (c.max_iters < 1 || c.max_iters > kHardMaxIters) return false;
    if (c.min_iters < 0 || c.min_iters > c.max_iters) return false;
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
    if (!finite(c.token_tol_scale) || c.token_tol_scale <= 0.0) return false;
    if (c.stall_window < 2) return false;
    if (!finite(c.divergence_limit) || c.divergence_limit < 1.0) return false;
    return true;
}

const char * config_reason(const Config & c) noexcept {
    if (config_valid(c)) return "OK";
    if (c.max_iters < 1 || c.max_iters > kHardMaxIters) return "NODATA:max-iters-out-of-range";
    if (c.min_iters < 0 || c.min_iters > c.max_iters) return "NODATA:min-iters-out-of-range";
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
    if (!finite(c.token_tol_scale) || c.token_tol_scale <= 0.0) {
        return "NODATA:token-tol-scale-out-of-range";
    }
    if (c.stall_window < 2) return "NODATA:stall-window-out-of-range";
    if (!finite(c.divergence_limit) || c.divergence_limit < 1.0) {
        return "NODATA:divergence-limit-out-of-range";
    }
    return "NODATA:invalid-config";
}

std::string sha256_hex(const void * data, size_t len) { return sha256_bytes(data, len); }

std::string sha256_hex(const std::string & text) { return sha256_bytes(text.data(), text.size()); }

std::string certificate_sha256(const Result & result) {
    const std::string canonical = canonical_receipt(result);
    return sha256_bytes(canonical.data(), canonical.size());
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

WiringSuggestion suggest_wiring(Mode mode, int32_t n_loops) {
    WiringSuggestion w;
    w.passes = clamp_i32(n_loops, 1, 8);
    switch (mode) {
        case Mode::Banach:
        case Mode::FixedCount:
            w.loop_mode = SuggestedLoopMode::AnchoredBanachCore;
            w.core_evaluations_per_step = 1;
            w.requires_graph_change = false;
            w.note = "maps to looped_transformer mode 1 (ANCHORED_BANACH_CORE); one core eval per pass";
            break;
        case Mode::HeunRk2:
            w.loop_mode = SuggestedLoopMode::HeunRk2Midpoint;
            w.core_evaluations_per_step = 2;
            w.requires_graph_change = false;
            w.note = "maps to looped_transformer mode 2 (HEUN_RK2_MIDPOINT); two core evals per pass";
            break;
        case Mode::Anderson:
            w.loop_mode = SuggestedLoopMode::FutureImplicit;
            w.core_evaluations_per_step = 1;
            w.requires_graph_change = true;
            w.note = "needs bounded history buffers across passes in llama-graph; not a single anchored blend";
            break;
        case Mode::Nesterov:
            w.loop_mode = SuggestedLoopMode::FutureImplicit;
            w.core_evaluations_per_step = 1;
            w.requires_graph_change = true;
            w.note = "needs previous-pass state for momentum; graph must carry two recurrent buffers";
            break;
        case Mode::Rk4Dopri:
            w.loop_mode = SuggestedLoopMode::FutureImplicit;
            w.core_evaluations_per_step = 6;
            w.requires_graph_change = true;
            w.note = "six core evals per accepted step with FSAL; needs accept/reject control in the graph driver";
            break;
    }
    return w;
}

} // namespace implicit_loop
} // namespace cyber_llama
