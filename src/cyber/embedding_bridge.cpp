// Cross-model embedding bridge / LATENT-BUS (Plan 39, cyber-llama D2 slice).
//
// Deterministic CPU numerical linear algebra with the C++17 standard library
// only. The solvers are a cyclic Jacobi symmetric eigensolver, a Cholesky
// solve, and a thin SVD built from the smaller Gram matrix. No randomness is
// used anywhere, so identical inputs give bit-identical parameters and SHAs.
//
// No quantum algorithm, no quantum speedup claim, no physical-dimension claim.

#include "cyber_llama/embedding_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace bridge {

namespace {

constexpr double kTiny = 1e-300;
constexpr double kMahaFloor = 0.5;

bool all_finite_f32(const float * a, size_t count) {
    if (a == nullptr) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(a[i])) {
            return false;
        }
    }
    return true;
}

bool all_finite_f64(const std::vector<double> & v) {
    for (double x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// Removes negative zero so equivalent results hash identically.
void normalize_zero(std::vector<double> & v) {
    for (double & x : v) {
        if (x == 0.0) {
            x = 0.0;
        }
    }
}

uint64_t element_count_u64(uint32_t a, uint32_t b) {
    return static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
}

bool method_valid(AlignmentMethod m) {
    return m == AlignmentMethod::Ridge || m == AlignmentMethod::Procrustes ||
           m == AlignmentMethod::CcaLike;
}

// -----------------------------------------------------------------------------
// SHA-256
// -----------------------------------------------------------------------------

uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(uint32_t h[8], const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t w[64];
    for (uint32_t i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4u + 0u]) << 24) |
               (static_cast<uint32_t>(block[i * 4u + 1u]) << 16) |
               (static_cast<uint32_t>(block[i * 4u + 2u]) << 8) |
               (static_cast<uint32_t>(block[i * 4u + 3u]));
    }
    for (uint32_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

// -----------------------------------------------------------------------------
// Small matrix helpers
// -----------------------------------------------------------------------------

void column_means(const std::vector<double> & x, uint32_t n, uint32_t d,
                  std::vector<double> & mean) {
    mean.assign(d, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < d; ++j) {
            mean[j] += x[static_cast<size_t>(i) * d + j];
        }
    }
    for (uint32_t j = 0; j < d; ++j) {
        mean[j] /= static_cast<double>(n);
    }
}

void column_vars(const std::vector<double> & x, uint32_t n, uint32_t d,
                 const std::vector<double> & mean, std::vector<double> & var) {
    var.assign(d, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < d; ++j) {
            const double c = x[static_cast<size_t>(i) * d + j] - mean[j];
            var[j] += c * c;
        }
    }
    for (uint32_t j = 0; j < d; ++j) {
        var[j] /= static_cast<double>(n);
    }
}

void center_copy(const std::vector<double> & x, uint32_t n, uint32_t d,
                 const std::vector<double> & mean, std::vector<double> & out) {
    out.resize(static_cast<size_t>(n) * d);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < d; ++j) {
            out[static_cast<size_t>(i) * d + j] =
                    x[static_cast<size_t>(i) * d + j] - mean[j];
        }
    }
}

// out = X^T Y / n, with X n x dx and Y n x dy.
void cross_cov(const std::vector<double> & x, uint32_t n, uint32_t dx,
               const std::vector<double> & y, uint32_t dy,
               std::vector<double> & out) {
    out.assign(static_cast<size_t>(dx) * dy, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t a = 0; a < dx; ++a) {
            const double xa = x[static_cast<size_t>(i) * dx + a];
            for (uint32_t b = 0; b < dy; ++b) {
                out[static_cast<size_t>(a) * dy + b] +=
                        xa * y[static_cast<size_t>(i) * dy + b];
            }
        }
    }
    const double inv = 1.0 / static_cast<double>(n);
    for (double & v : out) {
        v *= inv;
    }
}

// out (ra x cb) = a (ra x ca) * b (ca x cb).
void matmul(const std::vector<double> & a, uint32_t ra, uint32_t ca,
            const std::vector<double> & b, uint32_t cb,
            std::vector<double> & out) {
    out.assign(static_cast<size_t>(ra) * cb, 0.0);
    for (uint32_t i = 0; i < ra; ++i) {
        for (uint32_t k = 0; k < ca; ++k) {
            const double aik = a[static_cast<size_t>(i) * ca + k];
            if (aik == 0.0) {
                continue;
            }
            for (uint32_t j = 0; j < cb; ++j) {
                out[static_cast<size_t>(i) * cb + j] +=
                        aik * b[static_cast<size_t>(k) * cb + j];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Symmetric Jacobi eigensolver (cyclic sweeps, deterministic)
// -----------------------------------------------------------------------------

bool jacobi_eigen(std::vector<double> a, uint32_t n, uint32_t max_sweeps,
                  std::vector<double> & evals, std::vector<double> & evecs,
                  uint32_t & sweeps_used) {
    evals.assign(n, 0.0);
    evecs.assign(static_cast<size_t>(n) * n, 0.0);
    sweeps_used = 0;
    if (n == 0) {
        return false;
    }
    for (uint32_t i = 0; i < n; ++i) {
        evecs[static_cast<size_t>(i) * n + i] = 1.0;
    }
    if (n == 1) {
        evals[0] = a[0];
        return std::isfinite(evals[0]);
    }

    double max_diag = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        max_diag = std::max(max_diag, std::fabs(a[static_cast<size_t>(i) * n + i]));
    }
    double max_off = 0.0;
    for (uint32_t p = 0; p < n; ++p) {
        for (uint32_t q = p + 1; q < n; ++q) {
            max_off = std::max(max_off, std::fabs(a[static_cast<size_t>(p) * n + q]));
        }
    }
    if (max_off == 0.0) {
        for (uint32_t i = 0; i < n; ++i) {
            evals[i] = a[static_cast<size_t>(i) * n + i];
        }
        return true;
    }
    if (!std::isfinite(max_off) || !std::isfinite(max_diag)) {
        return false;
    }

    bool converged = false;
    for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        sweeps_used = sweep + 1;
        double off = 0.0;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                off = std::max(off, std::fabs(apq));
            }
        }
        if (off <= 1e-14 * (max_diag + 1.0)) {
            converged = true;
            break;
        }
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                if (apq == 0.0) {
                    continue;
                }
                const double app = a[static_cast<size_t>(p) * n + p];
                const double aqq = a[static_cast<size_t>(q) * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                double t = 0.0;
                if (!std::isfinite(theta)) {
                    t = 0.0; // fail closed; the convergence check decides
                } else if (std::fabs(theta) > 1e150) {
                    t = 0.5 / theta; // stable small root, avoids overflow
                } else {
                    const double sign = theta >= 0.0 ? 1.0 : -1.0;
                    t = sign / (std::fabs(theta) + std::hypot(theta, 1.0));
                }
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                const double tau = s / (1.0 + c);

                for (uint32_t k = 0; k < n; ++k) {
                    if (k == p || k == q) {
                        continue;
                    }
                    const double g = a[static_cast<size_t>(k) * n + p];
                    const double h = a[static_cast<size_t>(k) * n + q];
                    const double gp = g - s * (h + g * tau);
                    const double hq = h + s * (g - h * tau);
                    a[static_cast<size_t>(k) * n + p] = gp;
                    a[static_cast<size_t>(p) * n + k] = gp;
                    a[static_cast<size_t>(k) * n + q] = hq;
                    a[static_cast<size_t>(q) * n + k] = hq;
                }
                a[static_cast<size_t>(p) * n + p] = app - t * apq;
                a[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                a[static_cast<size_t>(p) * n + q] = 0.0;
                a[static_cast<size_t>(q) * n + p] = 0.0;

                for (uint32_t k = 0; k < n; ++k) {
                    const double vkp = evecs[static_cast<size_t>(k) * n + p];
                    const double vkq = evecs[static_cast<size_t>(k) * n + q];
                    evecs[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
                    evecs[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
        max_diag = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            max_diag = std::max(max_diag, std::fabs(a[static_cast<size_t>(i) * n + i]));
        }
    }
    if (!converged) {
        return false;
    }

    for (uint32_t i = 0; i < n; ++i) {
        evals[i] = a[static_cast<size_t>(i) * n + i];
    }
    // Descending eigenvalue order with a deterministic tie break.
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&evals](uint32_t x, uint32_t y) {
        return evals[x] > evals[y];
    });
    std::vector<double> sorted_eval(n);
    std::vector<double> sorted_vec(static_cast<size_t>(n) * n);
    for (uint32_t j = 0; j < n; ++j) {
        sorted_eval[j] = evals[order[j]];
        for (uint32_t i = 0; i < n; ++i) {
            sorted_vec[static_cast<size_t>(i) * n + j] =
                    evecs[static_cast<size_t>(i) * n + order[j]];
        }
    }
    evals.swap(sorted_eval);
    evecs.swap(sorted_vec);

    // Canonical sign: largest-magnitude component positive.
    for (uint32_t j = 0; j < n; ++j) {
        uint32_t pivot = 0;
        double best = -1.0;
        for (uint32_t i = 0; i < n; ++i) {
            const double v = std::fabs(evecs[static_cast<size_t>(i) * n + j]);
            if (v > best) {
                best = v;
                pivot = i;
            }
        }
        if (evecs[static_cast<size_t>(pivot) * n + j] < 0.0) {
            for (uint32_t i = 0; i < n; ++i) {
                evecs[static_cast<size_t>(i) * n + j] =
                        -evecs[static_cast<size_t>(i) * n + j];
            }
        }
    }
    return true;
}

// Thin SVD of M (rows x cols) via the eigenproblem of the smaller Gram matrix.
// Returns U (rows x r), V (cols x r), S (r), descending, with canonical signs.
bool thin_svd(const std::vector<double> & m, uint32_t rows, uint32_t cols,
              uint32_t max_rank, double tol, double min_energy,
              uint32_t max_sweeps, std::vector<double> & u_out,
              std::vector<double> & v_out, std::vector<double> & s_out,
              uint32_t & sweeps_used) {
    u_out.clear();
    v_out.clear();
    s_out.clear();
    sweeps_used = 0;
    if (rows == 0 || cols == 0 || max_rank == 0) {
        return false;
    }

    std::vector<double> evals;
    std::vector<double> evecs;
    std::vector<std::vector<double>> ucols;
    std::vector<std::vector<double>> vcols;
    std::vector<double> svals;

    if (cols <= rows) {
        std::vector<double> gram(static_cast<size_t>(cols) * cols, 0.0);
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t a = 0; a < cols; ++a) {
                const double mia = m[static_cast<size_t>(i) * cols + a];
                for (uint32_t b = 0; b < cols; ++b) {
                    gram[static_cast<size_t>(a) * cols + b] +=
                            mia * m[static_cast<size_t>(i) * cols + b];
                }
            }
        }
        if (!jacobi_eigen(gram, cols, max_sweeps, evals, evecs, sweeps_used)) {
            return false;
        }
        const double max_s = std::sqrt(std::max(evals[0], 0.0));
        if (!(max_s > 0.0) || !std::isfinite(max_s)) {
            return false;
        }
        for (uint32_t j = 0; j < cols && svals.size() < max_rank; ++j) {
            const double s = std::sqrt(std::max(evals[j], 0.0));
            if (s <= tol * max_s) {
                break;
            }
            std::vector<double> v(cols);
            for (uint32_t i = 0; i < cols; ++i) {
                v[i] = evecs[static_cast<size_t>(i) * cols + j];
            }
            std::vector<double> u(rows, 0.0);
            for (uint32_t i = 0; i < rows; ++i) {
                double acc = 0.0;
                for (uint32_t a = 0; a < cols; ++a) {
                    acc += m[static_cast<size_t>(i) * cols + a] * v[a];
                }
                u[i] = acc / s;
            }
            double norm = 0.0;
            for (double x : u) {
                norm += x * x;
            }
            norm = std::sqrt(norm);
            if (!(norm > 1e-12)) {
                continue;
            }
            for (double & x : u) {
                x /= norm;
            }
            ucols.push_back(u);
            vcols.push_back(v);
            svals.push_back(s);
        }
    } else {
        std::vector<double> gram(static_cast<size_t>(rows) * rows, 0.0);
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t a = 0; a < cols; ++a) {
                const double mia = m[static_cast<size_t>(i) * cols + a];
                for (uint32_t b = 0; b < rows; ++b) {
                    gram[static_cast<size_t>(i) * rows + b] +=
                            mia * m[static_cast<size_t>(b) * cols + a];
                }
            }
        }
        if (!jacobi_eigen(gram, rows, max_sweeps, evals, evecs, sweeps_used)) {
            return false;
        }
        const double max_s = std::sqrt(std::max(evals[0], 0.0));
        if (!(max_s > 0.0) || !std::isfinite(max_s)) {
            return false;
        }
        for (uint32_t j = 0; j < rows && svals.size() < max_rank; ++j) {
            const double s = std::sqrt(std::max(evals[j], 0.0));
            if (s <= tol * max_s) {
                break;
            }
            std::vector<double> u(rows);
            for (uint32_t i = 0; i < rows; ++i) {
                u[i] = evecs[static_cast<size_t>(i) * rows + j];
            }
            std::vector<double> v(cols, 0.0);
            for (uint32_t a = 0; a < cols; ++a) {
                double acc = 0.0;
                for (uint32_t i = 0; i < rows; ++i) {
                    acc += u[i] * m[static_cast<size_t>(i) * cols + a];
                }
                v[a] = acc / s;
            }
            double norm = 0.0;
            for (double x : v) {
                norm += x * x;
            }
            norm = std::sqrt(norm);
            if (!(norm > 1e-12)) {
                continue;
            }
            for (double & x : v) {
                x /= norm;
            }
            ucols.push_back(u);
            vcols.push_back(v);
            svals.push_back(s);
        }
    }

    // Energy-based rank selection: keep the shortest prefix that reaches
    // min_energy of the total Gram energy (0 disables the rule).
    if (min_energy > 0.0 && !svals.empty()) {
        double total_energy = 0.0;
        for (double e : evals) {
            total_energy += std::max(e, 0.0);
        }
        if (total_energy > 0.0) {
            double cumulative = 0.0;
            size_t keep = svals.size();
            for (size_t j = 0; j < svals.size(); ++j) {
                cumulative += svals[j] * svals[j];
                if (cumulative >= min_energy * total_energy) {
                    keep = j + 1;
                    break;
                }
            }
            ucols.resize(keep);
            vcols.resize(keep);
            svals.resize(keep);
        }
    }

    const uint32_t r = static_cast<uint32_t>(svals.size());
    if (r == 0) {
        return false;
    }
    u_out.assign(static_cast<size_t>(rows) * r, 0.0);
    v_out.assign(static_cast<size_t>(cols) * r, 0.0);
    for (uint32_t j = 0; j < r; ++j) {
        for (uint32_t i = 0; i < rows; ++i) {
            u_out[static_cast<size_t>(i) * r + j] = ucols[j][i];
        }
        for (uint32_t i = 0; i < cols; ++i) {
            v_out[static_cast<size_t>(i) * r + j] = vcols[j][i];
        }
    }
    s_out.swap(svals);
    return true;
}

// A x = b for symmetric positive definite A (n x n) and b (n x m).
// A is consumed; x is n x m.
bool cholesky_solve(std::vector<double> a, const std::vector<double> & b,
                    uint32_t n, uint32_t m, std::vector<double> & x) {
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double sum = a[static_cast<size_t>(i) * n + j];
            for (uint32_t k = 0; k < j; ++k) {
                sum -= a[static_cast<size_t>(i) * n + k] *
                       a[static_cast<size_t>(j) * n + k];
            }
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) {
                    return false;
                }
                a[static_cast<size_t>(i) * n + j] = std::sqrt(sum);
            } else {
                const double diag = a[static_cast<size_t>(j) * n + j];
                if (!(diag > 0.0)) {
                    return false;
                }
                a[static_cast<size_t>(i) * n + j] = sum / diag;
            }
        }
    }
    x = b;
    for (uint32_t col = 0; col < m; ++col) {
        for (uint32_t i = 0; i < n; ++i) {
            double acc = x[static_cast<size_t>(i) * m + col];
            for (uint32_t k = 0; k < i; ++k) {
                acc -= a[static_cast<size_t>(i) * n + k] *
                       x[static_cast<size_t>(k) * m + col];
            }
            x[static_cast<size_t>(i) * m + col] = acc / a[static_cast<size_t>(i) * n + i];
        }
        for (uint32_t ii = n; ii-- > 0;) {
            double acc = x[static_cast<size_t>(ii) * m + col];
            for (uint32_t k = ii + 1; k < n; ++k) {
                acc -= a[static_cast<size_t>(k) * n + ii] *
                       x[static_cast<size_t>(k) * m + col];
            }
            x[static_cast<size_t>(ii) * m + col] = acc / a[static_cast<size_t>(ii) * n + ii];
        }
    }
    return true;
}

// Symmetric inverse square root / square root from a Jacobi eigendecomposition.
bool matrix_power(const std::vector<double> & cov, uint32_t d, double exponent,
                  uint32_t max_sweeps, std::vector<double> & out,
                  std::vector<double> * spectrum, uint32_t & sweeps_used) {
    std::vector<double> evals;
    std::vector<double> evecs;
    if (!jacobi_eigen(cov, d, max_sweeps, evals, evecs, sweeps_used)) {
        return false;
    }
    const double max_eval = evals[0];
    if (!(max_eval > 0.0) || !std::isfinite(max_eval)) {
        return false;
    }
    const double floor = std::max(max_eval * 1e-12, kTiny);
    std::vector<double> powered(d);
    for (uint32_t i = 0; i < d; ++i) {
        powered[i] = std::pow(std::max(evals[i], floor), exponent);
    }
    out.assign(static_cast<size_t>(d) * d, 0.0);
    for (uint32_t a = 0; a < d; ++a) {
        for (uint32_t b = 0; b < d; ++b) {
            double acc = 0.0;
            for (uint32_t k = 0; k < d; ++k) {
                acc += evecs[static_cast<size_t>(a) * d + k] * powered[k] *
                       evecs[static_cast<size_t>(b) * d + k];
            }
            out[static_cast<size_t>(a) * d + b] = acc;
        }
    }
    if (spectrum != nullptr) {
        *spectrum = evals;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Canonical formatting
// -----------------------------------------------------------------------------

std::string format_double(double v) {
    if (v == 0.0) {
        v = 0.0;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

const char * bool_name(bool b) {
    return b ? "true" : "false";
}

void append_double_array(std::string & s, const char * key,
                         const std::vector<double> & v) {
    s += ",\"";
    s += key;
    s += "\":[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0) {
            s += ',';
        }
        s += format_double(v[i]);
    }
    s += ']';
}

std::string params_json(const AlignmentModel & m) {
    std::string s;
    s.reserve(256 + m.map.size() * 24 + m.src_mean.size() * 24);
    s += "{\"schema\":\"cyber.embedding_bridge.params.v1\"";
    s += ",\"method\":\"";
    s += alignment_method_name(m.method);
    s += '"';
    s += ",\"fit_status\":";
    s += std::to_string(static_cast<int32_t>(m.fit_status));
    s += ",\"calibrated\":";
    s += bool_name(m.calibrated);
    s += ",\"src_dim\":";
    s += std::to_string(m.src_dim);
    s += ",\"tgt_dim\":";
    s += std::to_string(m.tgt_dim);
    s += ",\"rank\":";
    s += std::to_string(m.rank);
    s += ",\"pairs\":";
    s += std::to_string(m.pairs);
    s += ",\"jacobi_sweeps\":";
    s += std::to_string(m.jacobi_sweeps);
    s += ",\"ridge_lambda\":";
    s += format_double(m.ridge_lambda);
    s += ",\"residual_rel_rms\":";
    s += format_double(m.residual_rel_rms);
    s += ",\"residual_rel_std\":";
    s += format_double(m.residual_rel_std);
    s += ",\"alignment_energy\":";
    s += format_double(m.alignment_energy);
    s += ",\"mean_canonical_corr\":";
    s += format_double(m.mean_canonical_corr);
    s += ",\"train_maha_mean\":";
    s += format_double(m.train_maha_mean);
    s += ",\"train_maha_std\":";
    s += format_double(m.train_maha_std);
    s += ",\"ood_maha_threshold\":";
    s += format_double(m.ood_maha_threshold);
    append_double_array(s, "src_mean", m.src_mean);
    append_double_array(s, "tgt_mean", m.tgt_mean);
    append_double_array(s, "src_var", m.src_var);
    append_double_array(s, "map", m.map);
    append_double_array(s, "bias", m.bias);
    append_double_array(s, "singular_values", m.singular_values);
    s += ",\"data_fingerprint\":\"";
    s += m.data_fingerprint;
    s += "\"}";
    return s;
}

std::string data_fingerprint(const float * src, const float * tgt, uint32_t n,
                             uint32_t src_dim, uint32_t tgt_dim) {
    std::vector<uint8_t> bytes;
    bytes.reserve(12 + (static_cast<size_t>(n) * (src_dim + tgt_dim)) * sizeof(float));
    const uint32_t header[3] = {src_dim, tgt_dim, n};
    const uint8_t * hp = reinterpret_cast<const uint8_t *>(header);
    bytes.insert(bytes.end(), hp, hp + sizeof(header));
    const uint8_t * sp = reinterpret_cast<const uint8_t *>(src);
    bytes.insert(bytes.end(), sp,
                 sp + static_cast<size_t>(n) * src_dim * sizeof(float));
    const uint8_t * tp = reinterpret_cast<const uint8_t *>(tgt);
    bytes.insert(bytes.end(), tp,
                 tp + static_cast<size_t>(n) * tgt_dim * sizeof(float));
    return bridge_sha256_hex(bytes.data(), bytes.size());
}

// -----------------------------------------------------------------------------
// Fit helpers
// -----------------------------------------------------------------------------

BridgeStatus fail_fit(AlignmentModel & out, AlignmentMethod method,
                      BridgeStatus status) {
    out = AlignmentModel{};
    out.method = method;
    out.fit_status = status;
    out.calibrated = false;
    return status;
}

} // namespace

// -----------------------------------------------------------------------------
// Status / reasons
// -----------------------------------------------------------------------------

const char * bridge_status_reason(BridgeStatus status) {
    switch (status) {
        case BridgeStatus::Ok:                return "OK";
        case BridgeStatus::InvalidArgument:   return "NODATA:invalid-argument";
        case BridgeStatus::NonFiniteInput:    return "NODATA:non-finite-input";
        case BridgeStatus::EmptyInput:        return "NODATA:empty-input";
        case BridgeStatus::Degenerate:        return "NODATA:degenerate";
        case BridgeStatus::DimensionTooLarge: return "NODATA:dimension-too-large";
        case BridgeStatus::InsufficientPairs: return "NODATA:insufficient-pairs";
        case BridgeStatus::NotCalibrated:     return "NODATA:bridge-not-calibrated";
        case BridgeStatus::LowConfidence:     return "RED:bridge-low-confidence";
        case BridgeStatus::OutOfDistribution: return "RED:bridge-out-of-distribution";
        case BridgeStatus::TamperDetected:    return "RED:bridge-tamper";
        case BridgeStatus::RightsDenied:      return "RED:bridge-rights-denied";
        case BridgeStatus::AuthorityDenied:   return "RED:bridge-authority-denied";
        case BridgeStatus::Disabled:          return "NODATA:bridge-wiring-disabled";
    }
    return "NODATA:unknown-status";
}

const char * bridge_execution_class() {
    return "CLASSICAL-NUMERICAL-LA:ridge-procrustes-cca";
}

const char * alignment_method_name(AlignmentMethod method) {
    switch (method) {
        case AlignmentMethod::Ridge:      return "ridge";
        case AlignmentMethod::Procrustes: return "procrustes";
        case AlignmentMethod::CcaLike:    return "cca-like";
    }
    return "unknown";
}

std::string bridge_sha256_hex(const void * data, size_t len) {
    static const uint32_t init[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint32_t h[8];
    std::memcpy(h, init, sizeof(h));

    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t remaining = len;
    uint8_t block[64];
    while (remaining >= 64) {
        sha256_compress(h, p);
        p += 64;
        remaining -= 64;
    }
    std::memset(block, 0, sizeof(block));
    if (remaining != 0) {
        std::memcpy(block, p, remaining);
    }
    block[remaining] = 0x80;
    if (remaining >= 56) {
        sha256_compress(h, block);
        std::memset(block, 0, sizeof(block));
    }
    const uint64_t bits = static_cast<uint64_t>(len) * 8u;
    for (uint32_t i = 0; i < 8; ++i) {
        block[63u - i] = static_cast<uint8_t>((bits >> (8u * i)) & 0xffu);
    }
    sha256_compress(h, block);

    char out[65];
    for (uint32_t i = 0; i < 8; ++i) {
        std::snprintf(out + 8u * i, 9, "%08x", h[i]);
    }
    return std::string(out, 64);
}

// -----------------------------------------------------------------------------
// Fit
// -----------------------------------------------------------------------------

BridgeStatus fit_alignment(
        const float * src,
        const float * tgt,
        uint32_t n_pairs,
        uint32_t src_dim,
        uint32_t tgt_dim,
        const AlignmentConfig & cfg,
        AlignmentModel & out) {
    out = AlignmentModel{};
    out.method = cfg.method;

    if (!method_valid(cfg.method)) {
        return fail_fit(out, cfg.method, BridgeStatus::InvalidArgument);
    }
    if (src == nullptr || tgt == nullptr) {
        return fail_fit(out, cfg.method, BridgeStatus::InvalidArgument);
    }
    if (n_pairs == 0 || src_dim == 0 || tgt_dim == 0) {
        return fail_fit(out, cfg.method, BridgeStatus::EmptyInput);
    }
    if (n_pairs > kMaxBridgePairs || src_dim > kMaxBridgeDim ||
        tgt_dim > kMaxBridgeDim) {
        return fail_fit(out, cfg.method, BridgeStatus::DimensionTooLarge);
    }
    if (element_count_u64(n_pairs, src_dim) > kMaxBridgeElements ||
        element_count_u64(n_pairs, tgt_dim) > kMaxBridgeElements ||
        element_count_u64(src_dim, src_dim) > kMaxBridgeElements ||
        element_count_u64(tgt_dim, tgt_dim) > kMaxBridgeElements ||
        element_count_u64(src_dim, tgt_dim) > kMaxBridgeElements) {
        return fail_fit(out, cfg.method, BridgeStatus::DimensionTooLarge);
    }
    if (cfg.max_rank == 0 || cfg.max_rank > kMaxBridgeDim ||
        cfg.min_pairs == 0 || cfg.min_pairs > kMaxBridgePairs ||
        cfg.max_jacobi_sweeps == 0 || cfg.max_jacobi_sweeps > 1000 ||
        !std::isfinite(cfg.ridge_lambda) || cfg.ridge_lambda < 0.0 ||
        !std::isfinite(cfg.rank_tolerance) || cfg.rank_tolerance < 0.0 ||
        cfg.rank_tolerance >= 1.0 ||
        !std::isfinite(cfg.min_retained_energy) ||
        cfg.min_retained_energy < 0.0 || cfg.min_retained_energy > 1.0) {
        return fail_fit(out, cfg.method, BridgeStatus::InvalidArgument);
    }
    if (cfg.method == AlignmentMethod::CcaLike && cfg.ridge_lambda <= 0.0) {
        return fail_fit(out, cfg.method, BridgeStatus::InvalidArgument);
    }
    if (!all_finite_f32(src, static_cast<size_t>(n_pairs) * src_dim) ||
        !all_finite_f32(tgt, static_cast<size_t>(n_pairs) * tgt_dim)) {
        return fail_fit(out, cfg.method, BridgeStatus::NonFiniteInput);
    }
    if (n_pairs < cfg.min_pairs) {
        return fail_fit(out, cfg.method, BridgeStatus::InsufficientPairs);
    }

    // Float inputs -> double working copies.
    std::vector<double> x(static_cast<size_t>(n_pairs) * src_dim);
    std::vector<double> y(static_cast<size_t>(n_pairs) * tgt_dim);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<double>(src[i]);
    }
    for (size_t i = 0; i < y.size(); ++i) {
        y[i] = static_cast<double>(tgt[i]);
    }

    std::vector<double> src_mean;
    std::vector<double> tgt_mean;
    std::vector<double> src_var;
    column_means(x, n_pairs, src_dim, src_mean);
    column_means(y, n_pairs, tgt_dim, tgt_mean);
    column_vars(x, n_pairs, src_dim, src_mean, src_var);

    double max_src_var = 0.0;
    for (double v : src_var) {
        max_src_var = std::max(max_src_var, v);
    }
    if (!(max_src_var > 0.0) || !std::isfinite(max_src_var)) {
        return fail_fit(out, cfg.method, BridgeStatus::Degenerate);
    }
    const double var_floor = std::max(max_src_var * 1e-12, kTiny);
    for (double & v : src_var) {
        v = std::max(v, var_floor);
    }

    std::vector<double> xc;
    std::vector<double> yc;
    center_copy(x, n_pairs, src_dim, src_mean, xc);
    center_copy(y, n_pairs, tgt_dim, tgt_mean, yc);

    std::vector<double> cxx;
    std::vector<double> cyy;
    std::vector<double> cxy;
    cross_cov(xc, n_pairs, src_dim, xc, src_dim, cxx);
    cross_cov(yc, n_pairs, tgt_dim, yc, tgt_dim, cyy);
    cross_cov(xc, n_pairs, src_dim, yc, tgt_dim, cxy);

    double trace_x = 0.0;
    double trace_y = 0.0;
    for (uint32_t i = 0; i < src_dim; ++i) {
        trace_x += cxx[static_cast<size_t>(i) * src_dim + i];
    }
    for (uint32_t i = 0; i < tgt_dim; ++i) {
        trace_y += cyy[static_cast<size_t>(i) * tgt_dim + i];
    }
    if (!(trace_x > 0.0) || !(trace_y > 0.0) ||
        !std::isfinite(trace_x) || !std::isfinite(trace_y)) {
        return fail_fit(out, cfg.method, BridgeStatus::Degenerate);
    }

    std::vector<double> w; // tgt_dim x src_dim
    std::vector<double> singular_values;
    double mean_canonical_corr = 0.0;
    uint32_t sweeps = 0;
    uint32_t rank = 0;

    if (cfg.method == AlignmentMethod::Ridge) {
        std::vector<double> a = cxx;
        for (uint32_t i = 0; i < src_dim; ++i) {
            a[static_cast<size_t>(i) * src_dim + i] += cfg.ridge_lambda;
        }
        std::vector<double> solved_map; // src_dim x tgt_dim
        bool solved = cholesky_solve(a, cxy, src_dim, tgt_dim, solved_map);
        if (!solved) {
            // Deterministic jitter fallback for a singular (lambda == 0) system.
            const double jitter = std::max(trace_x * 1e-10, 1e-12);
            for (uint32_t i = 0; i < src_dim; ++i) {
                a[static_cast<size_t>(i) * src_dim + i] += jitter;
            }
            solved = cholesky_solve(a, cxy, src_dim, tgt_dim, solved_map);
        }
        if (!solved || !all_finite_f64(solved_map)) {
            return fail_fit(out, cfg.method, BridgeStatus::Degenerate);
        }
        // Solve returns [src][tgt]; the model stores [tgt][src].
        w.assign(static_cast<size_t>(tgt_dim) * src_dim, 0.0);
        for (uint32_t c = 0; c < src_dim; ++c) {
            for (uint32_t r = 0; r < tgt_dim; ++r) {
                w[static_cast<size_t>(r) * src_dim + c] =
                        solved_map[static_cast<size_t>(c) * tgt_dim + r];
            }
        }
        std::vector<double> u;
        std::vector<double> v;
        std::vector<double> s;
        if (!thin_svd(w, tgt_dim, src_dim, cfg.max_rank, cfg.rank_tolerance,
                      cfg.min_retained_energy, cfg.max_jacobi_sweeps,
                      u, v, s, sweeps)) {
            return fail_fit(out, cfg.method, BridgeStatus::Degenerate);
        }
        singular_values = s;
        rank = static_cast<uint32_t>(s.size());
        const uint32_t natural_rank = std::min(src_dim, tgt_dim);
        if (rank < natural_rank) {
            // A genuine truncation: rebuild W from the retained spectrum.
            std::fill(w.begin(), w.end(), 0.0);
            for (uint32_t j = 0; j < rank; ++j) {
                for (uint32_t r = 0; r < tgt_dim; ++r) {
                    for (uint32_t c = 0; c < src_dim; ++c) {
                        w[static_cast<size_t>(r) * src_dim + c] +=
                                u[static_cast<size_t>(r) * rank + j] * s[j] *
                                v[static_cast<size_t>(c) * rank + j];
                    }
                }
            }
        }
    } else if (cfg.method == AlignmentMethod::Procrustes) {
        std::vector<double> u; // source directions, src_dim x rank
        std::vector<double> v; // target directions, tgt_dim x rank
        std::vector<double> s;
        // cxy is X^T Y (src_dim x tgt_dim); W = V U^T maps source to target.
        if (!thin_svd(cxy, src_dim, tgt_dim, cfg.max_rank, cfg.rank_tolerance,
                      cfg.min_retained_energy, cfg.max_jacobi_sweeps,
                      u, v, s, sweeps)) {
            return fail_fit(out, cfg.method, BridgeStatus::Degenerate);
        }
        singular_values = s;
        rank = static_cast<uint32_t>(s.size());
        w.assign(static_cast<size_t>(tgt_dim) * src_dim, 0.0);
        for (uint32_t j = 0; j < rank; ++j) {
            for (uint32_t r = 0; r < tgt_dim; ++r) {
                for (uint32_t c = 0; c < src_dim; ++c) {
                    w[static_cast<size_t>(r) * src_dim + c] +=
                            v[static_cast<size_t>(r) * rank + j] *
                            u[static_cast<size_t>(c) * rank + j];
                }
            }
        }
    } else { // CcaLike
        std::vector<double> inv_sqrt_x;
        std::vector<double> inv_sqrt_y;
        std::vector<double> sqrt_y;
        uint32_t sweeps_x = 0;
        uint32_t sweeps_y = 0;
        std::vector<double> reg_x = cxx;
        std::vector<double> reg_y = cyy;
        for (uint32_t i = 0; i < src_dim; ++i) {
            reg_x[static_cast<size_t>(i) * src_dim + i] += cfg.ridge_lambda;
        }
        for (uint32_t i = 0; i < tgt_dim; ++i) {
            reg_y[static_cast<size_t>(i) * tgt_dim + i] += cfg.ridge_lambda;
        }
        if (!matrix_power(reg_x, src_dim, -0.5, cfg.max_jacobi_sweeps,
                          inv_sqrt_x, nullptr, sweeps_x) ||
            !matrix_power(reg_y, tgt_dim, -0.5, cfg.max_jacobi_sweeps,
                          inv_sqrt_y, nullptr, sweeps_y) ||
            !matrix_power(reg_y, tgt_dim, 0.5, cfg.max_jacobi_sweeps,
                          sqrt_y, nullptr, sweeps_y)) {
            return fail_fit(out, cfg.method, BridgeStatus::Degenerate);
        }
        sweeps = std::max(sweeps_x, sweeps_y);

        std::vector<double> xw;
        std::vector<double> yw;
        matmul(xc, n_pairs, src_dim, inv_sqrt_x, src_dim, xw);
        matmul(yc, n_pairs, tgt_dim, inv_sqrt_y, tgt_dim, yw);

        std::vector<double> m;
        cross_cov(xw, n_pairs, src_dim, yw, tgt_dim, m); // src_dim x tgt_dim
        std::vector<double> u;
        std::vector<double> v;
        std::vector<double> s;
        if (!thin_svd(m, src_dim, tgt_dim, cfg.max_rank, cfg.rank_tolerance,
                      cfg.min_retained_energy, cfg.max_jacobi_sweeps,
                      u, v, s, sweeps)) {
            return fail_fit(out, cfg.method, BridgeStatus::Degenerate);
        }
        singular_values = s;
        rank = static_cast<uint32_t>(s.size());
        double corr_sum = 0.0;
        for (double c : s) {
            corr_sum += std::min(std::max(c, 0.0), 1.0);
        }
        mean_canonical_corr = rank == 0 ? 0.0 : corr_sum / static_cast<double>(rank);

        // core = V * S * U^T  (tgt_dim x src_dim)
        std::vector<double> core(static_cast<size_t>(tgt_dim) * src_dim, 0.0);
        for (uint32_t j = 0; j < rank; ++j) {
            for (uint32_t b = 0; b < tgt_dim; ++b) {
                for (uint32_t a = 0; a < src_dim; ++a) {
                    core[static_cast<size_t>(b) * src_dim + a] +=
                            v[static_cast<size_t>(b) * rank + j] * s[j] *
                            u[static_cast<size_t>(a) * rank + j];
                }
            }
        }
        std::vector<double> tmp;
        matmul(core, tgt_dim, src_dim, inv_sqrt_x, src_dim, tmp); // tgt x src
        matmul(sqrt_y, tgt_dim, tgt_dim, tmp, src_dim, w);        // tgt x src
    }

    if (rank == 0 || !all_finite_f64(w)) {
        return fail_fit(out, cfg.method, BridgeStatus::Degenerate);
    }

    std::vector<double> bias(tgt_dim);
    for (uint32_t r = 0; r < tgt_dim; ++r) {
        double acc = tgt_mean[r];
        for (uint32_t c = 0; c < src_dim; ++c) {
            acc -= w[static_cast<size_t>(r) * src_dim + c] * src_mean[c];
        }
        bias[r] = acc;
    }

    // Residual statistics on the paired fit.
    double sse = 0.0;
    double sst = 0.0;
    double rel2_sum = 0.0;
    std::vector<double> rels(n_pairs, 0.0);
    for (uint32_t i = 0; i < n_pairs; ++i) {
        double diff2 = 0.0;
        double y2 = 0.0;
        for (uint32_t r = 0; r < tgt_dim; ++r) {
            double yhat = bias[r];
            for (uint32_t c = 0; c < src_dim; ++c) {
                yhat += w[static_cast<size_t>(r) * src_dim + c] *
                        (x[static_cast<size_t>(i) * src_dim + c] - src_mean[c]);
            }
            const double yv = y[static_cast<size_t>(i) * tgt_dim + r];
            const double diff = yhat - yv;
            diff2 += diff * diff;
            y2 += yv * yv;
            const double centered = yv - tgt_mean[r];
            sst += centered * centered;
        }
        sse += diff2;
        const double rel = std::sqrt(diff2 / std::max(y2, kTiny));
        rels[i] = rel;
        rel2_sum += rel * rel;
    }
    const double residual_rms = std::sqrt(rel2_sum / static_cast<double>(n_pairs));
    double rel_mean = 0.0;
    for (double r : rels) {
        rel_mean += r;
    }
    rel_mean /= static_cast<double>(n_pairs);
    double rel_var = 0.0;
    for (double r : rels) {
        const double d = r - rel_mean;
        rel_var += d * d;
    }
    const double residual_std = std::sqrt(rel_var / static_cast<double>(n_pairs));
    double alignment_energy = sst > 0.0 ? 1.0 - sse / sst : 0.0;
    alignment_energy = std::min(std::max(alignment_energy, -1.0), 1.0);

    // OOD summary: Mahalanobis distance of each training source sample.
    std::vector<double> maha(n_pairs, 0.0);
    for (uint32_t i = 0; i < n_pairs; ++i) {
        double acc = 0.0;
        for (uint32_t d = 0; d < src_dim; ++d) {
            const double z = (x[static_cast<size_t>(i) * src_dim + d] - src_mean[d]) /
                             std::sqrt(src_var[d]);
            acc += z * z;
        }
        maha[i] = acc / static_cast<double>(src_dim);
    }
    double maha_mean = 0.0;
    for (double v : maha) {
        maha_mean += v;
    }
    maha_mean /= static_cast<double>(n_pairs);
    double maha_var = 0.0;
    for (double v : maha) {
        const double d = v - maha_mean;
        maha_var += d * d;
    }
    const double maha_std = std::sqrt(maha_var / static_cast<double>(n_pairs));
    if (!std::isfinite(maha_mean) || !std::isfinite(maha_std) ||
        !std::isfinite(residual_rms) || !std::isfinite(residual_std) ||
        !std::isfinite(alignment_energy)) {
        return fail_fit(out, cfg.method, BridgeStatus::Degenerate);
    }
    const double ood_threshold = maha_mean + 4.0 * maha_std + kMahaFloor;

    // Commit.
    out.method = cfg.method;
    out.fit_status = BridgeStatus::Ok;
    out.calibrated = true;
    out.src_dim = src_dim;
    out.tgt_dim = tgt_dim;
    out.rank = rank;
    out.pairs = n_pairs;
    out.jacobi_sweeps = sweeps;
    out.ridge_lambda = cfg.ridge_lambda;
    out.residual_rel_rms = residual_rms;
    out.residual_rel_std = residual_std;
    out.alignment_energy = alignment_energy;
    out.mean_canonical_corr = mean_canonical_corr;
    out.train_maha_mean = maha_mean;
    out.train_maha_std = maha_std;
    out.ood_maha_threshold = ood_threshold;
    out.src_mean = src_mean;
    out.tgt_mean = tgt_mean;
    out.src_var = src_var;
    out.map = w;
    out.bias = bias;
    out.singular_values = singular_values;
    out.data_fingerprint = data_fingerprint(src, tgt, n_pairs, src_dim, tgt_dim);

    std::vector<double> * all[] = {
        &out.src_mean, &out.tgt_mean, &out.src_var, &out.map, &out.bias,
        &out.singular_values,
    };
    for (std::vector<double> * v : all) {
        normalize_zero(*v);
    }
    out.params_sha = bridge_params_sha256(out);
    return BridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Verify / read side
// -----------------------------------------------------------------------------

BridgeStatus verify_alignment_model(const AlignmentModel & model) {
    if (!model.calibrated) {
        return BridgeStatus::NotCalibrated;
    }
    if (!method_valid(model.method) || model.src_dim == 0 || model.tgt_dim == 0 ||
        model.rank == 0 || model.pairs == 0 ||
        model.map.size() != static_cast<size_t>(model.src_dim) * model.tgt_dim ||
        model.bias.size() != model.tgt_dim ||
        model.src_mean.size() != model.src_dim ||
        model.tgt_mean.size() != model.tgt_dim ||
        model.src_var.size() != model.src_dim ||
        model.singular_values.size() != model.rank ||
        model.data_fingerprint.size() != 64 || model.params_sha.size() != 64) {
        return BridgeStatus::InvalidArgument;
    }
    const std::vector<double> * arrays[] = {
        &model.src_mean, &model.tgt_mean, &model.src_var, &model.map,
        &model.bias, &model.singular_values,
    };
    for (const std::vector<double> * v : arrays) {
        if (!all_finite_f64(*v)) {
            return BridgeStatus::NonFiniteInput;
        }
    }
    if (!std::isfinite(model.ridge_lambda) ||
        !std::isfinite(model.residual_rel_rms) ||
        !std::isfinite(model.residual_rel_std) ||
        !std::isfinite(model.alignment_energy) ||
        !std::isfinite(model.mean_canonical_corr) ||
        !std::isfinite(model.train_maha_mean) ||
        !std::isfinite(model.train_maha_std) ||
        !std::isfinite(model.ood_maha_threshold)) {
        return BridgeStatus::NonFiniteInput;
    }
    if (bridge_params_sha256(model) != model.params_sha) {
        return BridgeStatus::TamperDetected;
    }
    return BridgeStatus::Ok;
}

BridgeStatus estimate_confidence(
        const AlignmentModel & model,
        const float * src,
        uint32_t src_dim,
        BridgeConfidence & out) {
    out = BridgeConfidence{};
    const BridgeStatus integrity = verify_alignment_model(model);
    out.status = integrity;
    if (integrity != BridgeStatus::Ok) {
        return integrity;
    }
    if (src == nullptr || src_dim != model.src_dim) {
        out.status = BridgeStatus::InvalidArgument;
        return out.status;
    }
    if (!all_finite_f32(src, src_dim)) {
        out.status = BridgeStatus::NonFiniteInput;
        return out.status;
    }

    double maha = 0.0;
    for (uint32_t d = 0; d < src_dim; ++d) {
        const double z = (static_cast<double>(src[d]) - model.src_mean[d]) /
                         std::sqrt(model.src_var[d]);
        maha += z * z;
    }
    maha /= static_cast<double>(src_dim);
    if (!std::isfinite(maha)) {
        out.status = BridgeStatus::NonFiniteInput;
        return out.status;
    }

    out.mahalanobis = maha;
    out.ood_threshold = model.ood_maha_threshold;
    out.in_distribution = maha <= model.ood_maha_threshold;

    const double excess = std::max(0.0, maha - model.train_maha_mean);
    const double spread = std::max(model.train_maha_std, 0.1);
    const double expected = std::min(
            model.residual_rel_rms * (1.0 + excess / spread), 1e6);
    const double quality = 1.0 / (1.0 + std::max(0.0, expected));
    const double proximity = out.in_distribution
            ? 1.0
            : std::exp(-(maha - model.ood_maha_threshold) /
                       std::max(model.ood_maha_threshold, 1e-9));
    out.expected_rel_residual = expected;
    out.confidence = std::min(std::max(quality * proximity, 0.0), 1.0);
    out.status = BridgeStatus::Ok;
    return BridgeStatus::Ok;
}

BridgeStatus map_latent(
        const AlignmentModel & model,
        const float * src,
        uint32_t src_dim,
        std::vector<float> & out,
        BridgeConfidence * confidence) {
    out.clear();
    BridgeConfidence conf;
    const BridgeStatus status = estimate_confidence(model, src, src_dim, conf);
    if (confidence != nullptr) {
        *confidence = conf;
    }
    if (status != BridgeStatus::Ok) {
        return status;
    }
    std::vector<double> tmp(model.tgt_dim, 0.0);
    for (uint32_t r = 0; r < model.tgt_dim; ++r) {
        double acc = model.bias[r];
        for (uint32_t c = 0; c < model.src_dim; ++c) {
            acc += model.map[static_cast<size_t>(r) * model.src_dim + c] *
                   (static_cast<double>(src[c]) - model.src_mean[c]);
        }
        tmp[r] = acc;
    }
    if (!all_finite_f64(tmp)) {
        return BridgeStatus::NonFiniteInput;
    }
    out.resize(model.tgt_dim);
    for (uint32_t r = 0; r < model.tgt_dim; ++r) {
        out[r] = static_cast<float>(tmp[r]);
    }
    return BridgeStatus::Ok;
}

LatentProbe::LatentProbe(const AlignmentModel & model)
    : model_(&model), status_(verify_alignment_model(model)) {}

BridgeStatus LatentProbe::read(
        const float * src,
        uint32_t src_dim,
        std::vector<float> & out,
        BridgeConfidence * confidence) const {
    if (status_ != BridgeStatus::Ok) {
        out.clear();
        if (confidence != nullptr) {
            *confidence = BridgeConfidence{};
            confidence->status = status_;
        }
        return status_;
    }
    return map_latent(*model_, src, src_dim, out, confidence);
}

// -----------------------------------------------------------------------------
// Write gate
// -----------------------------------------------------------------------------

BridgeStatus gated_write_back(
        const AlignmentModel & model,
        const float * src,
        uint32_t src_dim,
        const WriteBackRights & rights,
        const WriteBackAuthority & authority,
        const WriteBackPolicy & policy,
        float * target_out,
        uint32_t target_capacity,
        WriteBackDecision & decision) {
    decision = WriteBackDecision{};

    if (!std::isfinite(policy.min_confidence) ||
        policy.min_confidence < 0.0 || policy.min_confidence > 1.0) {
        decision.status = BridgeStatus::InvalidArgument;
        decision.reason = bridge_status_reason(decision.status);
        return decision.status;
    }

    const BridgeStatus integrity = verify_alignment_model(model);
    if (integrity == BridgeStatus::Ok) {
        decision.gate_mask |= kGateModelVerified;
    } else {
        decision.status = integrity;
        decision.reason = bridge_status_reason(integrity);
        return decision.status;
    }
    // verify_alignment_model() already rejects an uncalibrated model.
    decision.gate_mask |= kGateCalibrated;
    if (rights.read_latent) {
        decision.gate_mask |= kGateRightsRead;
    } else {
        decision.status = BridgeStatus::RightsDenied;
        decision.reason = bridge_status_reason(decision.status);
        return decision.status;
    }
    if (rights.write_latent) {
        decision.gate_mask |= kGateRightsWrite;
    } else {
        decision.status = BridgeStatus::RightsDenied;
        decision.reason = bridge_status_reason(decision.status);
        return decision.status;
    }
    if (policy.require_verified_write) {
        if (!rights.write_verified) {
            decision.status = BridgeStatus::RightsDenied;
            decision.reason = bridge_status_reason(decision.status);
            return decision.status;
        }
        decision.gate_mask |= kGateRightsVerified;
    }
    if (authority.level >= kBridgeAuthorityOperator) {
        decision.gate_mask |= kGateAuthority;
    } else {
        decision.status = BridgeStatus::AuthorityDenied;
        decision.reason = bridge_status_reason(decision.status);
        return decision.status;
    }
    if (policy.require_signed_command && !authority.signed_command) {
        decision.status = BridgeStatus::AuthorityDenied;
        decision.reason = bridge_status_reason(decision.status);
        return decision.status;
    }
    if (authority.signed_command) {
        decision.gate_mask |= kGateSignedCommand;
    }

    BridgeConfidence conf;
    std::vector<float> mapped;
    const BridgeStatus map_status = map_latent(model, src, src_dim, mapped, &conf);
    decision.confidence = conf.confidence;
    decision.in_distribution = conf.in_distribution;
    if (map_status != BridgeStatus::Ok) {
        decision.status = map_status;
        decision.reason = bridge_status_reason(map_status);
        return decision.status;
    }
    if (!conf.in_distribution && !policy.allow_out_of_distribution) {
        decision.status = BridgeStatus::OutOfDistribution;
        decision.reason = bridge_status_reason(decision.status);
        return decision.status;
    }
    if (conf.in_distribution) {
        decision.gate_mask |= kGateInDistribution;
    }
    if (conf.confidence < policy.min_confidence) {
        decision.status = BridgeStatus::LowConfidence;
        decision.reason = bridge_status_reason(decision.status);
        return decision.status;
    }
    decision.gate_mask |= kGateConfidence;

    if (target_out == nullptr) {
        decision.status = BridgeStatus::InvalidArgument;
        decision.reason = bridge_status_reason(decision.status);
        return decision.status;
    }
    if (target_capacity < model.tgt_dim) {
        decision.status = BridgeStatus::DimensionTooLarge;
        decision.reason = bridge_status_reason(decision.status);
        return decision.status;
    }
    decision.gate_mask |= kGateTargetCapacity;

    for (uint32_t i = 0; i < model.tgt_dim; ++i) {
        target_out[i] = mapped[i];
    }
    decision.allowed = true;
    decision.status = BridgeStatus::Ok;
    decision.reason = bridge_status_reason(BridgeStatus::Ok);
    return BridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Canonical JSON / receipts
// -----------------------------------------------------------------------------

std::string bridge_params_canonical_json(const AlignmentModel & model) {
    return params_json(model);
}

std::string bridge_params_sha256(const AlignmentModel & model) {
    const std::string json = params_json(model);
    return bridge_sha256_hex(json.data(), json.size());
}

namespace {

void append_json_string(std::string & s, const std::string & v) {
    s += '"';
    for (unsigned char c : v) {
        switch (c) {
            case '"':  s += "\\\""; break;
            case '\\': s += "\\\\"; break;
            case '\b': s += "\\b"; break;
            case '\f': s += "\\f"; break;
            case '\n': s += "\\n"; break;
            case '\r': s += "\\r"; break;
            case '\t': s += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(c));
                    s += buf;
                } else {
                    s += static_cast<char>(c);
                }
                break;
        }
    }
    s += '"';
}

std::string receipt_json(const BridgeReceipt & r, bool include_sha) {
    std::string s;
    s += "{\"schema\":\"cyber.embedding_bridge.receipt.v1\"";
    s += ",\"status\":";
    s += std::to_string(static_cast<int32_t>(r.status));
    s += ",\"write_allowed\":";
    s += bool_name(r.write_allowed);
    s += ",\"calibrated\":";
    s += bool_name(r.calibrated);
    s += ",\"in_distribution\":";
    s += bool_name(r.in_distribution);
    s += ",\"confidence\":";
    s += format_double(r.confidence);
    s += ",\"gate_mask\":";
    s += std::to_string(r.gate_mask);
    s += ",\"gate_reason\":";
    append_json_string(s, r.gate_reason);
    s += ",\"params_sha\":";
    append_json_string(s, r.params_sha);
    if (include_sha) {
        s += ",\"receipt_sha\":";
        append_json_string(s, r.receipt_sha);
    }
    s += '}';
    return s;
}

} // namespace

BridgeStatus emit_bridge_receipt(
        const AlignmentModel & model,
        const WriteBackDecision & decision,
        BridgeReceipt & out) {
    out = BridgeReceipt{};
    // A receipt may never claim a successful write against an unfit or
    // tampered model, even if the caller passes an inconsistent decision.
    const BridgeStatus integrity = verify_alignment_model(model);
    const BridgeStatus status = (decision.status == BridgeStatus::Ok &&
                                 integrity != BridgeStatus::Ok)
            ? integrity
            : decision.status;
    out.status = status;
    out.write_allowed = decision.allowed && status == BridgeStatus::Ok;
    out.calibrated = model.calibrated;
    out.in_distribution = decision.in_distribution;
    out.confidence = decision.confidence;
    out.gate_mask = decision.gate_mask;
    out.gate_reason = decision.reason;
    out.params_sha = model.params_sha;
    const std::string preimage = receipt_json(out, false);
    out.receipt_sha = bridge_sha256_hex(preimage.data(), preimage.size());
    return status;
}

std::string bridge_receipt_canonical_json(const BridgeReceipt & receipt) {
    return receipt_json(receipt, true);
}

// -----------------------------------------------------------------------------
// Opt-in boosted alignment ensemble (N3b)
// -----------------------------------------------------------------------------

namespace {

// Exact double-precision per-vector projection used by the N3 driver:
// y = bias + map * (src - src_mean), with src values read as float input.
bool apply_model_f64(const AlignmentModel & m, const float * src,
                     uint32_t src_dim, std::vector<double> & out) {
    if (!m.calibrated || src == nullptr || src_dim != m.src_dim) {
        return false;
    }
    if (m.map.size() != static_cast<size_t>(m.tgt_dim) * m.src_dim ||
        m.bias.size() != m.tgt_dim || m.src_mean.size() != m.src_dim) {
        return false;
    }
    out.assign(m.tgt_dim, 0.0);
    for (uint32_t r = 0; r < m.tgt_dim; ++r) {
        double acc = m.bias[r];
        for (uint32_t c = 0; c < m.src_dim; ++c) {
            acc += m.map[static_cast<size_t>(r) * m.src_dim + c] *
                   (static_cast<double>(src[c]) - m.src_mean[c]);
        }
        out[r] = acc;
    }
    return all_finite_f64(out);
}

std::string ensemble_params_json(const AlignmentEnsemble & e) {
    std::string s;
    s.reserve(512 + e.models.size() * 96);
    s += "{\"schema\":\"cyber.embedding_bridge.ensemble.v1\"";
    s += ",\"enabled\":";
    s += bool_name(e.enabled);
    s += ",\"calibrated\":";
    s += bool_name(e.calibrated);
    s += ",\"boost_enabled\":";
    s += bool_name(e.boost.enabled);
    s += ",\"boost_max_rounds\":";
    s += std::to_string(e.boost.max_rounds);
    s += ",\"fit_status\":";
    s += std::to_string(static_cast<int32_t>(e.fit_status));
    s += ",\"src_dim\":";
    s += std::to_string(e.src_dim);
    s += ",\"tgt_dim\":";
    s += std::to_string(e.tgt_dim);
    s += ",\"rounds_requested\":";
    s += std::to_string(e.rounds_requested);
    s += ",\"rounds_completed\":";
    s += std::to_string(e.rounds_completed);
    s += ",\"train_residual_rel_rms\":";
    s += format_double(e.train_residual_rel_rms);
    s += ",\"models\":[";
    for (size_t i = 0; i < e.models.size(); ++i) {
        if (i != 0) {
            s += ',';
        }
        const AlignmentModel & m = e.models[i];
        s += "{\"method\":\"";
        s += alignment_method_name(m.method);
        s += "\",\"fit_status\":";
        s += std::to_string(static_cast<int32_t>(m.fit_status));
        s += ",\"calibrated\":";
        s += bool_name(m.calibrated);
        s += ",\"src_dim\":";
        s += std::to_string(m.src_dim);
        s += ",\"tgt_dim\":";
        s += std::to_string(m.tgt_dim);
        s += ",\"rank\":";
        s += std::to_string(m.rank);
        s += ",\"params_sha\":\"";
        s += m.params_sha;
        s += "\"}";
    }
    s += "]}";
    return s;
}

} // namespace

std::string ensemble_params_canonical_json(const AlignmentEnsemble & ensemble) {
    return ensemble_params_json(ensemble);
}

std::string ensemble_sha256(const AlignmentEnsemble & ensemble) {
    const std::string json = ensemble_params_json(ensemble);
    return bridge_sha256_hex(json.data(), json.size());
}

BridgeStatus fit_alignment_boosted(
        const float * src,
        const float * tgt,
        uint32_t      n_pairs,
        uint32_t      src_dim,
        uint32_t      tgt_dim,
        const AlignmentConfig & cfg,
        const AlignmentBoostConfig & boost_cfg,
        AlignmentEnsemble & out) {
    out = AlignmentEnsemble{};
    out.boost = boost_cfg;
    if (!boost_cfg.enabled) {
        out.enabled = false;
        out.calibrated = false;
        out.fit_status = BridgeStatus::Disabled;
        return BridgeStatus::Disabled;
    }
    if (boost_cfg.max_rounds > kMaxBridgeBoostRounds) {
        out.enabled = true;
        out.calibrated = false;
        out.fit_status = BridgeStatus::InvalidArgument;
        return BridgeStatus::InvalidArgument;
    }

    AlignmentModel base;
    BridgeStatus st = fit_alignment(src, tgt, n_pairs, src_dim, tgt_dim, cfg, base);
    if (st != BridgeStatus::Ok) {
        out.enabled = true;
        out.calibrated = false;
        out.fit_status = st;
        return st;
    }
    st = verify_alignment_model(base);
    if (st != BridgeStatus::Ok) {
        out.enabled = true;
        out.calibrated = false;
        out.fit_status = st;
        return st;
    }

    out.enabled = true;
    out.calibrated = true;
    out.src_dim = src_dim;
    out.tgt_dim = tgt_dim;
    out.rounds_requested = boost_cfg.max_rounds;
    out.rounds_completed = 0;
    out.models.clear();
    out.models.push_back(base);

    const size_t train_elems = static_cast<size_t>(n_pairs) * tgt_dim;
    for (uint32_t round = 0; round < boost_cfg.max_rounds; ++round) {
        // Residual of the current ensemble on the training pairs, summed in
        // model order exactly as the frozen N3 driver.
        std::vector<double> cur(train_elems, 0.0);
        bool map_ok = true;
        for (const AlignmentModel & mm : out.models) {
            for (uint32_t i = 0; i < n_pairs; ++i) {
                const float * src_row = src + static_cast<size_t>(i) * src_dim;
                std::vector<double> part;
                if (!apply_model_f64(mm, src_row, src_dim, part)) {
                    map_ok = false;
                    break;
                }
                for (uint32_t a = 0; a < tgt_dim; ++a) {
                    cur[static_cast<size_t>(i) * tgt_dim + a] += part[a];
                }
            }
            if (!map_ok) {
                break;
            }
        }
        if (!map_ok) {
            break;
        }
        std::vector<float> resid(train_elems);
        for (size_t i = 0; i < train_elems; ++i) {
            resid[i] = static_cast<float>(
                    static_cast<double>(tgt[i]) - cur[i]);
        }
        AlignmentModel mr;
        st = fit_alignment(src, resid.data(), n_pairs, src_dim, tgt_dim, cfg, mr);
        if (st != BridgeStatus::Ok) {
            break;
        }
        if (verify_alignment_model(mr) != BridgeStatus::Ok) {
            break;
        }
        out.models.push_back(mr);
        ++out.rounds_completed;
    }

    // Final ensemble relative RMS residual on the fitted training pairs.
    double num = 0.0;
    double den = 0.0;
    for (uint32_t i = 0; i < n_pairs; ++i) {
        const float * src_row = src + static_cast<size_t>(i) * src_dim;
        std::vector<double> pred(tgt_dim, 0.0);
        for (const AlignmentModel & mm : out.models) {
            std::vector<double> part;
            if (!apply_model_f64(mm, src_row, src_dim, part)) {
                out.fit_status = BridgeStatus::NonFiniteInput;
                out.calibrated = false;
                out.enabled = false;
                return out.fit_status;
            }
            for (uint32_t a = 0; a < tgt_dim; ++a) {
                pred[a] += part[a];
            }
        }
        for (uint32_t a = 0; a < tgt_dim; ++a) {
            const double y = static_cast<double>(
                    tgt[static_cast<size_t>(i) * tgt_dim + a]);
            const double e = pred[a] - y;
            num += e * e;
            den += y * y;
        }
    }
    out.train_residual_rel_rms =
            std::sqrt(num / std::max(den, kTiny));
    if (!std::isfinite(out.train_residual_rel_rms)) {
        out.fit_status = BridgeStatus::NonFiniteInput;
        out.calibrated = false;
        out.enabled = false;
        return out.fit_status;
    }
    out.fit_status = BridgeStatus::Ok;
    out.ensemble_sha = ensemble_sha256(out);
    return BridgeStatus::Ok;
}

BridgeStatus verify_alignment_ensemble(const AlignmentEnsemble & ensemble) {
    if (!ensemble.boost.enabled) {
        return BridgeStatus::Disabled;
    }
    if (!ensemble.enabled || !ensemble.calibrated) {
        return BridgeStatus::NotCalibrated;
    }
    if (ensemble.ensemble_sha.size() != 64 ||
        ensemble_sha256(ensemble) != ensemble.ensemble_sha) {
        return BridgeStatus::TamperDetected;
    }
    if (!std::isfinite(ensemble.train_residual_rel_rms)) {
        return BridgeStatus::NonFiniteInput;
    }
    if (ensemble.models.empty() || ensemble.src_dim == 0 ||
        ensemble.tgt_dim == 0 ||
        ensemble.boost.max_rounds > kMaxBridgeBoostRounds ||
        ensemble.rounds_requested > ensemble.boost.max_rounds ||
        ensemble.rounds_completed > ensemble.rounds_requested ||
        ensemble.models.size() !=
                static_cast<size_t>(ensemble.rounds_completed) + 1u) {
        return BridgeStatus::InvalidArgument;
    }
    for (const AlignmentModel & m : ensemble.models) {
        const BridgeStatus st = verify_alignment_model(m);
        if (st != BridgeStatus::Ok) {
            return st;
        }
        if (m.src_dim != ensemble.src_dim || m.tgt_dim != ensemble.tgt_dim) {
            return BridgeStatus::InvalidArgument;
        }
    }
    return BridgeStatus::Ok;
}

BridgeStatus map_latent_ensemble_f64(
        const AlignmentEnsemble & ensemble,
        const float * src,
        uint32_t      src_dim,
        std::vector<double> & out,
        BridgeConfidence * confidence) {
    out.clear();
    if (confidence != nullptr) {
        *confidence = BridgeConfidence{};
    }
    const BridgeStatus integrity = verify_alignment_ensemble(ensemble);
    if (integrity != BridgeStatus::Ok) {
        if (confidence != nullptr) {
            confidence->status = integrity;
        }
        return integrity;
    }
    if (src == nullptr || src_dim != ensemble.src_dim) {
        if (confidence != nullptr) {
            confidence->status = BridgeStatus::InvalidArgument;
        }
        return BridgeStatus::InvalidArgument;
    }
    if (!all_finite_f32(src, src_dim)) {
        if (confidence != nullptr) {
            confidence->status = BridgeStatus::NonFiniteInput;
        }
        return BridgeStatus::NonFiniteInput;
    }
    BridgeConfidence conf;
    const BridgeStatus cst =
            estimate_confidence(ensemble.models[0], src, src_dim, conf);
    if (confidence != nullptr) {
        *confidence = conf;
    }
    if (cst != BridgeStatus::Ok) {
        return cst;
    }
    std::vector<double> acc(ensemble.tgt_dim, 0.0);
    for (const AlignmentModel & mm : ensemble.models) {
        std::vector<double> part;
        if (!apply_model_f64(mm, src, src_dim, part)) {
            out.clear();
            return BridgeStatus::NonFiniteInput;
        }
        for (uint32_t a = 0; a < ensemble.tgt_dim; ++a) {
            acc[a] += part[a];
        }
    }
    if (!all_finite_f64(acc)) {
        out.clear();
        return BridgeStatus::NonFiniteInput;
    }
    out = std::move(acc);
    return BridgeStatus::Ok;
}

BridgeStatus map_latent_ensemble(
        const AlignmentEnsemble & ensemble,
        const float * src,
        uint32_t      src_dim,
        std::vector<float> & out,
        BridgeConfidence * confidence) {
    out.clear();
    std::vector<double> tmp;
    const BridgeStatus st =
            map_latent_ensemble_f64(ensemble, src, src_dim, tmp, confidence);
    if (st != BridgeStatus::Ok) {
        return st;
    }
    out.resize(tmp.size());
    for (size_t i = 0; i < tmp.size(); ++i) {
        const float f = static_cast<float>(tmp[i]);
        if (!std::isfinite(f)) {
            out.clear();
            return BridgeStatus::NonFiniteInput;
        }
        out[i] = f;
    }
    return BridgeStatus::Ok;
}

} // namespace bridge
} // namespace cyber_llama
