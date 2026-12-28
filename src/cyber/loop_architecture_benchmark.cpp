// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_architecture_benchmark; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// R328 - unified matched-budget benchmark of looped-reasoning mechanisms.
// Classical CPU arithmetic only; every task is SYNTHETIC. No quantum,
// physical-time or live-model claim. See the header for the full boundary.
//
// Reuse honesty:
//   * R308 implicit_loop_solver is called directly for the banach/heun/
//     anderson/nesterov/dopri5 arms.
//   * R312 latent_loop_search is called directly for the latent beam/greedy
//     arms.
//   * R310 multi_timescale_loop's Engine is a token-sequence processor with its
//     own weights, not a fixed-point solver over an arbitrary F, so it cannot
//     be matched on the same operator. The multi-timescale arms are thin local
//     adapters that follow its documented phase/memory/Floquet semantics and
//     reuse its deterministic pattern fixture helper.

#include "cyber_llama/loop_architecture_benchmark.hpp"

#include "cyber_llama/implicit_loop_solver.hpp"
#include "cyber_llama/latent_loop_search.hpp"
#include "cyber_llama/multi_timescale_loop.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace loop_bench {

// ===========================================================================
// Self-contained SHA-256 (FIPS 180-4)
// ===========================================================================

namespace {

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

void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (uint32_t i = 0; i < 16u; ++i) {
        w[i] = (static_cast<uint32_t>(block[4u * i]) << 24u) |
               (static_cast<uint32_t>(block[4u * i + 1u]) << 16u) |
               (static_cast<uint32_t>(block[4u * i + 2u]) << 8u) |
               static_cast<uint32_t>(block[4u * i + 3u]);
    }
    for (uint32_t i = 16; i < 64u; ++i) {
        const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (uint32_t i = 0; i < 64u; ++i) {
        const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + kShaK[i] + w[i];
        const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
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

} // namespace

std::string sha256_hex(std::string_view data) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint8_t * bytes = reinterpret_cast<const uint8_t *>(data.data());
    const size_t len = data.size();
    size_t offset = 0;
    while (offset + 64u <= len) {
        sha256_transform(state, bytes + offset);
        offset += 64u;
    }
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = len - offset;
    if (rem > 0u) std::memcpy(tail, bytes + offset, rem);
    tail[rem] = 0x80u;
    const size_t tail_blocks = (rem + 1u + 8u <= 64u) ? 1u : 2u;
    const uint64_t bits = static_cast<uint64_t>(len) * 8u;
    for (uint32_t i = 0; i < 8u; ++i) {
        tail[tail_blocks * 64u - 1u - i] = static_cast<uint8_t>((bits >> (8u * i)) & 0xffu);
    }
    for (size_t b = 0; b < tail_blocks; ++b) sha256_transform(state, tail + 64u * b);
    char out[65];
    for (uint32_t i = 0; i < 8u; ++i) {
        std::snprintf(out + 8u * i, 9u, "%08x", state[i]);
    }
    out[64] = '\0';
    return std::string(out, 64u);
}

bool is_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != 64u) return false;
    for (char c : hex) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) return false;
    }
    return true;
}

// ===========================================================================
// Small deterministic helpers and JSON
// ===========================================================================

namespace {

namespace ils = cyber_llama::implicit_loop;
namespace lls = cyber_llama::latent_loop_search;

constexpr double kPi = 3.14159265358979323846;
constexpr double kParityEpsilon = 1.0e-9;

bool finite_d(double v) noexcept { return std::isfinite(v); }

bool finite_vec(const std::vector<double> & v) noexcept {
    for (double x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

double l2_norm(const std::vector<double> & v) noexcept {
    double sum = 0.0;
    for (double x : v) sum += x * x;
    return std::sqrt(sum);
}

double l2_norm(const double * v, uint32_t n) noexcept {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) sum += v[i] * v[i];
    return std::sqrt(sum);
}

double rms_diff(const double * a, const double * b, uint32_t n) noexcept {
    if (n == 0u) return 0.0;
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double d = a[i] - b[i];
        sum += d * d;
    }
    return std::sqrt(sum / static_cast<double>(n));
}

double clamp_d(double v, double lo, double hi) noexcept {
    if (!std::isfinite(v)) return lo;
    return std::min(std::max(v, lo), hi);
}

// Deterministic splitmix64 stream (fixtures only; no model weights).
uint64_t splitmix64(uint64_t & state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

double next_unit(uint64_t & state) noexcept { // [-1, 1)
    const uint64_t r = splitmix64(state) >> 11u;
    return static_cast<double>(r) / 9007199254740992.0 * 2.0 - 1.0;
}

std::vector<double> random_unit(uint32_t n, uint64_t seed) {
    std::vector<double> v(n, 0.0);
    uint64_t s = seed;
    for (uint32_t i = 0; i < n; ++i) v[i] = next_unit(s);
    return v;
}

std::vector<double> random_pm1(uint32_t n, uint64_t seed) {
    std::vector<double> v(n, 0.0);
    uint64_t s = seed;
    for (uint32_t i = 0; i < n; ++i) v[i] = (splitmix64(s) >> 63u) != 0u ? 1.0 : -1.0;
    return v;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out += '"';
    for (char raw : s) {
        const unsigned char c = static_cast<unsigned char>(raw);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += raw;
                }
                break;
        }
    }
    out += '"';
    return out;
}

std::string json_bool(bool v) { return v ? "true" : "false"; }

std::string json_u64(uint64_t v) { return std::to_string(v); }

std::string json_i64(int64_t v) { return std::to_string(v); }

// Finite numbers are emitted with round-trip precision; non-finite metrics are
// typed absence tokens, never bare NaN/Inf (which are invalid JSON).
std::string json_metric(double v) {
    if (std::isnan(v)) return "\"NODATA:nan\"";
    if (std::isinf(v)) return v > 0.0 ? "\"RED:+inf\"" : "\"RED:-inf\"";
    if (v == 0.0) return "0"; // normalize -0
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

bool same_bits(double a, double b) noexcept {
    if (std::isnan(a) && std::isnan(b)) return true;
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

bool same_vec(const std::vector<double> & a, const std::vector<double> & b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!same_bits(a[i], b[i])) return false;
    }
    return true;
}

// ===========================================================================
// Dense linear algebra for the linear fixtures
// ===========================================================================

using Matrix = std::vector<double>; // n*n row-major

Matrix mat_identity(uint32_t n) {
    Matrix a(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) a[static_cast<size_t>(i) * n + i] = 1.0;
    return a;
}

// Block-diagonal 2x2 rotations rho * [[cos, -sin], [sin, cos]], with the angle
// growing per block.
Matrix mat_rotations(uint32_t n, double theta0, double dtheta, double rho) {
    Matrix a(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; i += 2u) {
        const double theta = theta0 + dtheta * static_cast<double>(i / 2u);
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        a[static_cast<size_t>(i) * n + i] = rho * c;
        a[static_cast<size_t>(i) * n + (i + 1u)] = -rho * s;
        a[static_cast<size_t>(i + 1u) * n + i] = rho * s;
        a[static_cast<size_t>(i + 1u) * n + (i + 1u)] = rho * c;
    }
    return a;
}

Matrix mat_rank_one(const std::vector<double> & u, double weight) {
    const uint32_t n = static_cast<uint32_t>(u.size());
    Matrix a(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            a[static_cast<size_t>(i) * n + j] = weight * u[i] * u[j];
        }
    }
    return a;
}

void mat_add_scaled(Matrix & dst, const Matrix & src, double scale) {
    for (size_t i = 0; i < dst.size(); ++i) dst[i] += scale * src[i];
}

// Gauss-Jordan with partial pivoting. Returns false on (near) singularity.
bool solve_linear_system(Matrix a, std::vector<double> b, std::vector<double> & x) {
    const uint32_t n = static_cast<uint32_t>(b.size());
    for (uint32_t col = 0; col < n; ++col) {
        uint32_t pivot = col;
        double best = std::fabs(a[static_cast<size_t>(col) * n + col]);
        for (uint32_t row = col + 1u; row < n; ++row) {
            const double v = std::fabs(a[static_cast<size_t>(row) * n + col]);
            if (v > best) {
                best = v;
                pivot = row;
            }
        }
        if (!(best > 1.0e-14)) return false;
        if (pivot != col) {
            for (uint32_t j = 0; j < n; ++j) {
                std::swap(a[static_cast<size_t>(pivot) * n + j],
                          a[static_cast<size_t>(col) * n + j]);
            }
            std::swap(b[pivot], b[col]);
        }
        const double diag = a[static_cast<size_t>(col) * n + col];
        for (uint32_t j = col; j < n; ++j) a[static_cast<size_t>(col) * n + j] /= diag;
        b[col] /= diag;
        for (uint32_t row = 0; row < n; ++row) {
            if (row == col) continue;
            const double factor = a[static_cast<size_t>(row) * n + col];
            if (factor == 0.0) continue;
            for (uint32_t j = col; j < n; ++j) {
                a[static_cast<size_t>(row) * n + j] -=
                    factor * a[static_cast<size_t>(col) * n + j];
            }
            b[row] -= factor * b[col];
        }
    }
    x = std::move(b);
    for (double v : x) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

// ===========================================================================
// Synthetic task fixtures
// ===========================================================================

struct Task {
    TaskFamily family = TaskFamily::Contraction;
    const char * name = "";
    uint32_t dim = 0;
    uint64_t seed = 0;
    double residual_tol = 1.0e-6;
    double target_tol = 1.0e-3;
    double divergence_norm = 1.0e6;
    std::vector<double> initial;
    std::vector<double> reference; // planted fixed point / pattern (may be empty)
    double reference_energy = 0.0;  // optimization only
    Matrix a;                      // linear part (linear + divergent families)
    std::vector<double> b;         // affine term
    std::vector<std::vector<double>> patterns; // associative recall
    std::vector<double> pattern_weights;
    double beta = 0.0;
    double decay = 0.0;
    double lr = 0.0;
};

double optimization_energy(const Task & task, const std::vector<double> & h) {
    (void)task;
    const double x = h[0];
    double e = (x * x - 1.0) * (x * x - 1.0) + 0.05 * x;
    for (size_t i = 1; i < h.size(); ++i) e += 0.05 * h[i] * h[i];
    return e;
}

bool task_eval(const Task & task, const double * h, double * out) {
    const uint32_t n = task.dim;
    switch (task.family) {
        case TaskFamily::AssociativeRecall: {
            std::vector<double> wh(n, 0.0);
            for (size_t p = 0; p < task.patterns.size(); ++p) {
                const std::vector<double> & xi = task.patterns[p];
                double proj = 0.0;
                for (uint32_t i = 0; i < n; ++i) proj += xi[i] * h[i];
                proj /= static_cast<double>(n);
                const double w = task.pattern_weights[p];
                for (uint32_t i = 0; i < n; ++i) wh[i] += w * proj * xi[i];
            }
            for (uint32_t i = 0; i < n; ++i) {
                out[i] = std::tanh(task.beta * (wh[i] - task.decay * h[i]));
            }
            return true;
        }
        case TaskFamily::OptimizationLocalMin: {
            const double g0 = 4.0 * h[0] * (h[0] * h[0] - 1.0) + 0.05;
            out[0] = h[0] - task.lr * g0;
            for (uint32_t i = 1; i < n; ++i) out[i] = h[i] - task.lr * 0.1 * h[i];
            return true;
        }
        case TaskFamily::DivergentTrap: {
            for (uint32_t i = 0; i < n; ++i) {
                double acc = task.b[i];
                for (uint32_t j = 0; j < n; ++j) {
                    acc += task.a[static_cast<size_t>(i) * n + j] * h[j];
                }
                out[i] = acc + 0.2 * std::sin(2.3 * h[i] + 0.1 * static_cast<double>(i));
            }
            return true;
        }
        default: { // linear affine families
            for (uint32_t i = 0; i < n; ++i) {
                double acc = task.b[i];
                for (uint32_t j = 0; j < n; ++j) {
                    acc += task.a[static_cast<size_t>(i) * n + j] * h[j];
                }
                out[i] = acc;
            }
            return true;
        }
    }
}

// Family metric: lower is better. Divergent trap has no reference, so its
// metric is the exact final residual supplied by the caller.
double task_error(const Task & task, const std::vector<double> & h, double final_residual) {
    switch (task.family) {
        case TaskFamily::AssociativeRecall: {
            const std::vector<double> & target = task.patterns[0];
            double overlap = 0.0;
            for (uint32_t i = 0; i < task.dim; ++i) overlap += target[i] * h[i];
            overlap /= static_cast<double>(task.dim);
            return 1.0 - clamp_d(overlap, -1.0, 1.0);
        }
        case TaskFamily::OptimizationLocalMin:
            return std::max(0.0, optimization_energy(task, h) - task.reference_energy);
        case TaskFamily::DivergentTrap:
            return final_residual;
        default: {
            if (task.reference.empty()) return std::numeric_limits<double>::quiet_NaN();
            double sum = 0.0;
            for (uint32_t i = 0; i < task.dim; ++i) {
                const double d = h[i] - task.reference[i];
                sum += d * d;
            }
            return std::sqrt(sum / static_cast<double>(task.dim));
        }
    }
}

Task make_task(TaskFamily family, uint32_t dim, uint64_t seed) {
    Task task;
    task.family = family;
    task.name = task_family_name(family);
    task.dim = dim;
    task.seed = seed;
    task.initial.assign(dim, 0.0);
    task.b.assign(dim, 0.0);
    const double dn = static_cast<double>(dim);

    switch (family) {
        case TaskFamily::Contraction: {
            task.a = mat_identity(dim);
            for (double & v : task.a) v *= 0.5;
            for (uint32_t i = 0; i < dim; ++i) task.b[i] = 1.0;
            task.residual_tol = 1.0e-6;
            task.target_tol = 1.0e-3;
            break;
        }
        case TaskFamily::IllConditioned: {
            // One eigenvalue 0.99 (very slow), the rest 0.02: an ill-conditioned
            // contraction whose slow mode dominates the error.
            std::vector<double> u(dim, 1.0 / std::sqrt(dn));
            std::vector<double> v(dim, 0.0);
            for (uint32_t i = 0; i < dim; ++i) v[i] = (i % 2u == 0u) ? 1.0 : -1.0;
            const double vn = l2_norm(v);
            for (double & x : v) x /= vn;
            task.a = mat_rank_one(u, 0.99);
            Matrix fast = mat_identity(dim);
            mat_add_scaled(fast, mat_rank_one(u, -1.0), 1.0);
            mat_add_scaled(task.a, fast, 0.02);
            for (uint32_t i = 0; i < dim; ++i) task.b[i] = u[i] + 0.5 * v[i];
            task.residual_tol = 1.0e-6;
            task.target_tol = 1.0e-2;
            break;
        }
        case TaskFamily::Oscillatory: {
            task.a = mat_rotations(dim, 2.2, 0.0, 0.9);
            for (uint32_t i = 0; i < dim; ++i) {
                task.b[i] = 0.3 + 0.05 * static_cast<double>(i);
            }
            task.residual_tol = 1.0e-6;
            task.target_tol = 1.0e-2;
            break;
        }
        case TaskFamily::AssociativeRecall: {
            task.patterns.push_back(random_pm1(dim, seed + 1u));
            task.patterns.push_back(random_pm1(dim, seed + 2u));
            task.patterns.push_back(random_pm1(dim, seed + 3u));
            task.pattern_weights = {2.0, 1.0, 1.0};
            task.beta = 2.0;
            task.decay = 0.2;
            const std::vector<double> noise = random_unit(dim, seed + 99u);
            for (uint32_t i = 0; i < dim; ++i) {
                task.initial[i] = 0.35 * task.patterns[0][i] +
                                  0.65 * task.patterns[1][i] + 0.05 * noise[i];
            }
            task.reference = task.patterns[0];
            task.residual_tol = 5.0e-2;
            task.target_tol = 1.0e-1; // overlap >= 0.9 with the planted pattern
            break;
        }
        case TaskFamily::LongHorizonRetention: {
            // Every mode has magnitude 0.995: uniformly slow, so early input has
            // to be retained for a long horizon (distinct from the spread of the
            // ill-conditioned family).
            task.a = mat_rotations(dim, 0.15, 0.05, 0.995);
            for (uint32_t i = 0; i < dim; ++i) task.b[i] = 1.0;
            task.residual_tol = 1.0e-4;
            task.target_tol = 5.0e-2;
            break;
        }
        case TaskFamily::OptimizationLocalMin: {
            task.lr = 0.05;
            task.initial[0] = 1.2;
            for (uint32_t i = 1; i < dim; ++i) {
                task.initial[i] = 0.1 * std::sin(static_cast<double>(i));
            }
            double best = std::numeric_limits<double>::infinity();
            for (int k = 0; k <= 20000; ++k) {
                const double x = -1.5 + 2.0 * static_cast<double>(k) / 20000.0;
                std::vector<double> probe(dim, 0.0);
                probe[0] = x;
                best = std::min(best, optimization_energy(task, probe));
            }
            task.reference_energy = best;
            task.residual_tol = 1.0e-4;
            task.target_tol = 1.0e-2;
            break;
        }
        case TaskFamily::UnimodalParity: {
            task.a = mat_identity(dim);
            for (double & v : task.a) v *= 0.4;
            for (uint32_t i = 0; i < dim; ++i) {
                const double p = (i % 2u == 0u) ? 1.0 : -1.0;
                task.b[i] = 0.6 * p;
            }
            task.reference.resize(dim);
            for (uint32_t i = 0; i < dim; ++i) {
                task.reference[i] = (i % 2u == 0u) ? 1.0 : -1.0;
            }
            task.residual_tol = 1.0e-6;
            task.target_tol = 1.0e-3;
            break;
        }
        case TaskFamily::DivergentTrap: {
            task.a = mat_rotations(dim, 0.7, 0.1, 1.6);
            for (uint32_t i = 0; i < dim; ++i) {
                task.b[i] = 0.3 + 0.1 * static_cast<double>(i);
                task.initial[i] = 1.0;
            }
            task.residual_tol = 1.0e-3;
            task.target_tol = 1.0e-3;
            break;
        }
    }

    // Closed-form planted fixed point for the linear families.
    if (family == TaskFamily::Contraction || family == TaskFamily::IllConditioned ||
        family == TaskFamily::Oscillatory || family == TaskFamily::LongHorizonRetention ||
        family == TaskFamily::UnimodalParity) {
        Matrix system = mat_identity(dim);
        mat_add_scaled(system, task.a, -1.0);
        std::vector<double> ref;
        if (solve_linear_system(system, task.b, ref)) task.reference = std::move(ref);
    }
    return task;
}

// ===========================================================================
// Budgeted evaluation wrapper shared by every arm
// ===========================================================================

struct EvalCounter {
    const Task * task = nullptr;
    uint64_t budget = 0;
    uint64_t calls = 0;
    bool exhausted = false;
    bool nonfinite = false;
    bool diverged = false;
};

bool counter_eval(EvalCounter & counter, const double * h, double * out) {
    if (counter.task == nullptr) return false;
    if (counter.calls >= counter.budget) {
        counter.exhausted = true;
        return false;
    }
    ++counter.calls;
    if (!task_eval(*counter.task, h, out)) return false;
    for (uint32_t i = 0; i < counter.task->dim; ++i) {
        if (!std::isfinite(out[i])) {
            counter.nonfinite = true;
            return false;
        }
    }
    if (l2_norm(out, counter.task->dim) > counter.task->divergence_norm) {
        counter.diverged = true;
        return false;
    }
    return true;
}

// ===========================================================================
// Arm outcomes
// ===========================================================================

struct ArmOutcome {
    RunStatus status = RunStatus::NoDataInvalidConfig;
    uint64_t arm_evaluations = 0;
    uint64_t self_reported_evaluations = 0;
    uint32_t loop_iterations = 0;
    uint32_t accepted_steps = 0;
    uint32_t rejected_steps = 0;
    uint32_t fallback_count = 0;
    std::vector<double> final_state;
    double initial_residual = 0.0;
    double final_residual = 0.0;
    double best_residual = 0.0;
    bool converged = false;
    bool diverged = false;
    bool receipt_verified = false;
    std::string arm_receipt_sha256;
    uint64_t state_bytes = 0;
};

RunStatus status_from_counter(const EvalCounter & counter, bool adaptive) {
    if (counter.nonfinite) return RunStatus::RedNonFinite;
    if (counter.diverged) return RunStatus::RedDiverged;
    if (counter.exhausted && adaptive) return RunStatus::NoDataBudgetExhausted;
    return RunStatus::Ok;
}

// ---------------------------------------------------------------------------
// Local controls: plain recursive / fixed-count
// ---------------------------------------------------------------------------

ArmOutcome run_plain(const Task & task, uint32_t budget, uint32_t max_loops, double tol,
                     bool fixed_count) {
    ArmOutcome out;
    out.state_bytes = 2u * task.dim * sizeof(double);
    EvalCounter counter;
    counter.task = &task;
    counter.budget = budget;
    std::vector<double> h = task.initial;
    std::vector<double> f(task.dim, 0.0);
    if (!counter_eval(counter, h.data(), f.data())) {
        out.status = status_from_counter(counter, !fixed_count);
        if (out.status == RunStatus::Ok) out.status = RunStatus::NoDataOperatorError;
        return out;
    }
    out.initial_residual = rms_diff(f.data(), h.data(), task.dim);
    out.best_residual = out.initial_residual;
    bool converged = false;
    while (out.loop_iterations < max_loops) {
        const double res = rms_diff(f.data(), h.data(), task.dim);
        if (!fixed_count && res <= tol) {
            converged = true;
            break;
        }
        if (counter.calls >= budget) break;
        h = f;
        if (!counter_eval(counter, h.data(), f.data())) break;
        ++out.loop_iterations;
        ++out.accepted_steps;
        const double next = rms_diff(f.data(), h.data(), task.dim);
        out.best_residual = std::min(out.best_residual, next);
        if (!fixed_count && next <= tol) {
            converged = true;
            break;
        }
    }
    out.arm_evaluations = counter.calls;
    out.self_reported_evaluations = counter.calls;
    out.final_state = h;
    out.final_residual = rms_diff(f.data(), h.data(), task.dim);
    out.converged = converged || out.final_residual <= tol;
    out.diverged = counter.diverged;
    if (!counter.nonfinite && !counter.diverged && !fixed_count && !out.converged &&
        counter.calls >= budget) {
        out.status = RunStatus::NoDataBudgetExhausted;
    } else {
        out.status = status_from_counter(counter, !fixed_count);
    }
    if (out.final_state.size() == task.dim && finite_vec(out.final_state) &&
        finite_d(out.final_residual)) {
        out.arm_receipt_sha256 = sha256_hex(
            "r328-local|plain|" + std::to_string(fixed_count ? 1 : 0) + "|" +
            std::to_string(counter.calls) + "|" + json_metric(out.final_residual));
        out.receipt_verified = true;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Multi-timescale adapter (R310 documented semantics)
// ---------------------------------------------------------------------------

struct MtFlags {
    bool memory = false;
    bool phase = false;
    bool floquet = false;
};

ArmOutcome run_multi_timescale(const Task & task, uint32_t budget, uint32_t max_loops,
                               double tol, MtFlags flags) {
    const uint32_t d = task.dim;
    const uint32_t m = d / 2u;
    constexpr uint32_t kHarmonics = 3;
    constexpr double kFreq[kHarmonics] = {1.0, 2.0, 3.0};
    constexpr double kPhi[kHarmonics] = {0.0, 1.0471975511965976, 2.0943951023931953};
    constexpr uint32_t kAdapters = 4;
    constexpr double kAdapterScale[kAdapters] = {0.7, 0.85, 1.0, 1.15};
    constexpr double kFastStep = 0.35;
    constexpr double kMemDecay = 0.95;
    constexpr double kMemWrite = 0.2;
    constexpr double kMemRead = 0.2;
    constexpr double kMemMaxNorm = 64.0;
    constexpr double kReadMaxNorm = 32.0;
    constexpr uint32_t kFloquetSubharmonic = 2u;
    constexpr uint32_t kTokenPeriod = 4u;

    ArmOutcome out;
    out.state_bytes = 2u * d * sizeof(double) +
                      static_cast<uint64_t>(m) * m * sizeof(double) +
                      4u * m * sizeof(double);

    EvalCounter counter;
    counter.task = &task;
    counter.budget = budget;

    std::vector<double> h = task.initial;
    std::vector<double> f(d, 0.0);
    std::vector<double> mem(static_cast<size_t>(m) * m, 0.0);
    std::vector<double> key(m, 0.0);
    std::vector<double> val(m, 0.0);
    std::vector<double> read(m, 0.0);
    // R310's deterministic pattern fixture seeds the slow-memory query
    // projection (documented reuse; no model weights are derived from it).
    const std::vector<double> projection = cyber_llama::mtl::pattern_vector(m, task.seed, 0x328u);

    if (!counter_eval(counter, h.data(), f.data())) {
        out.status = status_from_counter(counter, true);
        if (out.status == RunStatus::Ok) out.status = RunStatus::NoDataOperatorError;
        return out;
    }
    out.initial_residual = rms_diff(f.data(), h.data(), d);
    out.best_residual = out.initial_residual;
    bool converged = false;
    const uint32_t horizon = std::max(1u, max_loops);

    while (out.loop_iterations < max_loops && counter.calls < budget) {
        const double res = rms_diff(f.data(), h.data(), d);
        if (res <= tol) {
            converged = true;
            break;
        }
        double e0 = 0.0;
        double e1 = 0.0;
        if (flags.phase) {
            for (uint32_t k = 0; k < kHarmonics; ++k) {
                const double theta =
                    2.0 * kPi * (kFreq[k] * static_cast<double>(out.loop_iterations) /
                                     static_cast<double>(horizon) +
                                 static_cast<double>(out.loop_iterations + 1u) /
                                     static_cast<double>(kTokenPeriod)) +
                    kPhi[k];
                e0 += std::cos(theta);
                e1 += std::sin(theta);
            }
            e0 /= static_cast<double>(kHarmonics);
            e1 /= static_cast<double>(kHarmonics);
        }
        const double step = clamp_d(kFastStep * (flags.phase ? (1.0 + 0.25 * e0) : 1.0),
                                    0.05, 0.95);
        const uint32_t adapter =
            flags.phase
                ? std::min(kAdapters - 1u,
                           static_cast<uint32_t>((e1 * 0.5 + 0.5) * kAdapters))
                : 0u;
        const double scale = kAdapterScale[adapter];
        for (uint32_t i = 0; i < d; ++i) {
            h[i] += step * scale * (f[i] - h[i]);
        }

        if (flags.memory) {
            // R310 documented shape: key half drives a slow fast-weight memory,
            // the read corrects the value half (h_value <- h_value + g_r r).
            double knorm = 0.0;
            for (uint32_t i = 0; i < m; ++i) {
                key[i] = projection[i] * h[i];
                val[i] = f[m + i] - h[m + i];
                knorm += key[i] * key[i];
            }
            knorm = std::sqrt(knorm);
            if (knorm > 1.0e-12) {
                for (uint32_t i = 0; i < m; ++i) key[i] /= knorm;
            }
            const bool write = !flags.floquet ||
                               (out.loop_iterations % kFloquetSubharmonic == 0u);
            if (write) {
                for (uint32_t i = 0; i < m; ++i) {
                    for (uint32_t j = 0; j < m; ++j) {
                        mem[static_cast<size_t>(i) * m + j] =
                            kMemDecay * mem[static_cast<size_t>(i) * m + j] +
                            kMemWrite * val[i] * key[j];
                    }
                }
                double fro = 0.0;
                for (double v : mem) fro += v * v;
                fro = std::sqrt(fro);
                if (fro > kMemMaxNorm) {
                    const double s = kMemMaxNorm / fro;
                    for (double & v : mem) v *= s;
                }
            }
            for (uint32_t i = 0; i < m; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < m; ++j) {
                    acc += mem[static_cast<size_t>(i) * m + j] * key[j];
                }
                read[i] = acc;
            }
            double rnorm = 0.0;
            for (double v : read) rnorm += v * v;
            rnorm = std::sqrt(rnorm);
            if (rnorm > kReadMaxNorm) {
                const double s = kReadMaxNorm / rnorm;
                for (double & v : read) v *= s;
                rnorm = kReadMaxNorm;
            }
            // Trust region: the slow-memory correction may not exceed half of
            // the current residual, so a bounded F keeps a bounded iterate.
            double residual_norm = 0.0;
            for (uint32_t i = 0; i < d; ++i) {
                const double r = f[i] - h[i];
                residual_norm += r * r;
            }
            residual_norm = std::sqrt(residual_norm);
            double scale = kMemRead;
            const double cap = 0.5 * residual_norm;
            if (rnorm > 0.0 && scale * rnorm > cap) scale = cap / rnorm;
            for (uint32_t i = 0; i < m; ++i) h[m + i] += scale * read[i];
        }

        ++out.loop_iterations;
        ++out.accepted_steps;
        if (!counter_eval(counter, h.data(), f.data())) break;
        out.best_residual =
            std::min(out.best_residual, rms_diff(f.data(), h.data(), d));
    }

    out.arm_evaluations = counter.calls;
    out.self_reported_evaluations = counter.calls;
    out.final_state = h;
    out.final_residual = rms_diff(f.data(), h.data(), d);
    out.converged = converged || out.final_residual <= tol;
    out.diverged = counter.diverged;
    out.status = status_from_counter(counter, true);
    if (out.status == RunStatus::Ok && !out.converged && counter.calls >= budget) {
        out.status = RunStatus::NoDataBudgetExhausted;
    }
    if (counter.nonfinite) out.status = RunStatus::RedNonFinite;
    if (counter.diverged) out.status = RunStatus::RedDiverged;
    if (out.final_state.size() == d && finite_vec(out.final_state) &&
        finite_d(out.final_residual)) {
        out.arm_receipt_sha256 =
            sha256_hex("r328-local|mt|" + std::to_string(flags.memory ? 1 : 0) +
                       std::to_string(flags.phase ? 1 : 0) +
                       std::to_string(flags.floquet ? 1 : 0) + "|" +
                       std::to_string(counter.calls) + "|" +
                       json_metric(out.final_residual));
        out.receipt_verified = true;
    }
    return out;
}

// ---------------------------------------------------------------------------
// R308 implicit_loop_solver adapter
// ---------------------------------------------------------------------------

int32_t r308_eval(const double * h, double * out, int32_t dim, void * ctx) {
    EvalCounter * counter = static_cast<EvalCounter *>(ctx);
    if (counter == nullptr || counter->task == nullptr) return -2;
    if (dim != static_cast<int32_t>(counter->task->dim)) return -2;
    return counter_eval(*counter, h, out) ? 0 : -1;
}

RunStatus map_r308_status(implicit_loop::Status status, const EvalCounter & counter) {
    using S = implicit_loop::Status;
    switch (status) {
        case S::Converged: return RunStatus::Ok;
        case S::MaxIters: return RunStatus::Ok; // completed, not converged
        case S::Stalled: return RunStatus::RedStalled;
        case S::Diverged: return RunStatus::RedDiverged;
        case S::NoDataInvalidConfig: return RunStatus::NoDataInvalidConfig;
        case S::NoDataNonFinite: return RunStatus::RedNonFinite;
        case S::NoDataEmpty: return RunStatus::NoDataInvalidConfig;
        case S::NoDataOperatorError:
            if (counter.exhausted) return RunStatus::NoDataBudgetExhausted;
            if (counter.nonfinite) return RunStatus::RedNonFinite;
            if (counter.diverged) return RunStatus::RedDiverged;
            return RunStatus::NoDataOperatorError;
    }
    return RunStatus::NoDataOperatorError;
}

ArmOutcome run_r308(const Task & task, Mechanism arm, const Config & config) {
    ArmOutcome out;
    ils::Mode mode = ils::Mode::Banach;
    switch (arm) {
        case Mechanism::BanachDamped: mode = ils::Mode::Banach; break;
        case Mechanism::HeunRk2: mode = ils::Mode::HeunRk2; break;
        case Mechanism::Anderson: mode = ils::Mode::Anderson; break;
        case Mechanism::Nesterov: mode = ils::Mode::Nesterov; break;
        case Mechanism::DormandPrince: mode = ils::Mode::Rk4Dopri; break;
        default: mode = ils::Mode::Banach; break;
    }
    EvalCounter counter;
    counter.task = &task;
    counter.budget = config.eval_budget;

    ils::Problem problem;
    problem.dim = static_cast<int32_t>(task.dim);
    problem.eval = r308_eval;
    problem.ctx = &counter;

    ils::Config ils_cfg = ils::default_config(mode);
    const uint32_t budget = config.eval_budget;
    switch (mode) {
        case ils::Mode::HeunRk2:
            ils_cfg.max_iters = static_cast<int32_t>(std::max(1u, (budget - 1u) / 2u));
            break;
        case ils::Mode::Rk4Dopri:
            ils_cfg.max_iters = static_cast<int32_t>(std::max(1u, (budget - 1u) / 7u));
            break;
        default:
            ils_cfg.max_iters = static_cast<int32_t>(std::max(1u, budget - 1u));
            break;
    }
    ils_cfg.min_iters = 0;
    ils_cfg.tol = config.residual_tol;
    ils_cfg.damping = (mode == ils::Mode::Banach) ? 0.7 : 1.0;
    ils_cfg.momentum = (mode == ils::Mode::Nesterov) ? 0.6 : 0.5;
    ils_cfg.step_scale = 0.5;
    ils_cfg.rtol = 1.0e-6;
    ils_cfg.atol = 1.0e-9;
    ils_cfg.per_token_halt = true;
    ils_cfg.divergence_limit = 1.0e8;

    const ils::Result result = ils::solve_vector(problem, task.initial.data(), ils_cfg);
    out.arm_evaluations = counter.calls;
    out.self_reported_evaluations = static_cast<uint64_t>(result.stats.evaluations);
    out.loop_iterations = static_cast<uint32_t>(std::max(0, result.stats.iterations));
    out.accepted_steps = static_cast<uint32_t>(std::max(0, result.stats.accepted_steps));
    out.rejected_steps = static_cast<uint32_t>(std::max(0, result.stats.rejected_steps));
    out.fallback_count = static_cast<uint32_t>(std::max(0, result.stats.fallback_count));
    out.initial_residual = result.stats.initial_residual;
    out.final_residual = result.stats.final_residual;
    out.best_residual = result.stats.best_residual;
    out.converged = result.status == ils::Status::Converged;
    out.diverged = result.status == ils::Status::Diverged || counter.diverged;
    out.final_state = result.h;
    out.status = map_r308_status(result.status, counter);
    out.receipt_verified = ils::verify_certificate(result);
    out.arm_receipt_sha256 = result.certificate_sha256;
    if (out.receipt_verified == false && result.status == ils::Status::Converged) {
        out.status = RunStatus::RedTamper;
    }
    switch (mode) {
        case ils::Mode::HeunRk2: out.state_bytes = 3u * task.dim * sizeof(double); break;
        case ils::Mode::Anderson: out.state_bytes = 6u * task.dim * sizeof(double); break;
        case ils::Mode::Nesterov: out.state_bytes = 3u * task.dim * sizeof(double); break;
        case ils::Mode::Rk4Dopri: out.state_bytes = 9u * task.dim * sizeof(double); break;
        default: out.state_bytes = 2u * task.dim * sizeof(double); break;
    }
    return out;
}

// ---------------------------------------------------------------------------
// R312 latent_loop_search adapter
// ---------------------------------------------------------------------------

latent_loop_search::CallbackStatus r312_transition(
    const latent_loop_search::TransitionRequest & request,
    latent_loop_search::TransitionOutput & output, void * ctx) {
    using CLS = latent_loop_search::CallbackStatus;
    EvalCounter * counter = static_cast<EvalCounter *>(ctx);
    if (counter == nullptr || counter->task == nullptr || request.state == nullptr) {
        return CLS::Error;
    }
    if (request.dim != counter->task->dim) return CLS::Error;
    std::vector<double> next(counter->task->dim, 0.0);
    if (!counter_eval(*counter, request.state, next.data())) {
        if (counter->exhausted) return CLS::Error;
        if (counter->nonfinite) return CLS::NonFinite;
        if (counter->diverged) return CLS::Diverged;
        return CLS::Error;
    }
    output.next_state = std::move(next);
    return CLS::Ok;
}

latent_loop_search::CallbackStatus r312_score(
    const latent_loop_search::ScoreRequest & request,
    latent_loop_search::ScoreOutput & output, void * ctx) {
    using CLS = latent_loop_search::CallbackStatus;
    EvalCounter * counter = static_cast<EvalCounter *>(ctx);
    if (counter == nullptr || counter->task == nullptr || request.state == nullptr) {
        return CLS::Error;
    }
    if (request.dim != counter->task->dim) return CLS::Error;
    std::vector<double> f(counter->task->dim, 0.0);
    if (!counter_eval(*counter, request.state, f.data())) {
        if (counter->exhausted) return CLS::Error;
        if (counter->nonfinite) return CLS::NonFinite;
        if (counter->diverged) return CLS::Diverged;
        return CLS::Error;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < counter->task->dim; ++i) {
        const double d = f[i] - request.state[i];
        sum += d * d;
    }
    const double residual = std::sqrt(sum / static_cast<double>(counter->task->dim));
    output.energy = 0.5 * sum;
    const std::vector<double> state(request.state, request.state + request.dim);
    output.error = task_error(*counter->task, state, residual);
    return CLS::Ok;
}

RunStatus map_r312_status(latent_loop_search::Status status, const EvalCounter & counter) {
    using S = latent_loop_search::Status;
    if (counter.exhausted) return RunStatus::NoDataBudgetExhausted;
    switch (status) {
        case S::Ok: return RunStatus::Ok;
        case S::NoDataInvalidConfig:
        case S::NoDataInvalidEnvironment: return RunStatus::NoDataInvalidConfig;
        case S::NoDataMissingVerifier:
        case S::NoDataVerifierUnavailable: return RunStatus::NoDataUnavailable;
        case S::NoDataBudgetExhausted: return RunStatus::NoDataBudgetExhausted;
        case S::NoDataCallbackFailed: return RunStatus::NoDataOperatorError;
        case S::RedNonFinite: return RunStatus::RedNonFinite;
        case S::RedDiverged: return RunStatus::RedDiverged;
        case S::RedVerifierNotIndependent:
        case S::RedVerifierInvalidScore: return RunStatus::NoDataUnavailable;
        case S::RedTamper: return RunStatus::RedTamper;
        case S::RedCallbackShape: return RunStatus::NoDataOperatorError;
    }
    return RunStatus::NoDataOperatorError;
}

ArmOutcome run_r312(const Task & task, Mechanism arm, const Config & config) {
    ArmOutcome out;
    EvalCounter counter;
    counter.task = &task;
    counter.budget = config.eval_budget;

    lls::Environment env;
    env.task_id = task.name;
    env.synthetic_task = lls::SyntheticTask::Custom;
    env.dim = task.dim;
    env.initial_state = task.initial;
    env.success_energy =
        0.5 * static_cast<double>(task.dim) * task.residual_tol * task.residual_tol;
    env.success_residual = task.residual_tol;
    env.task_seed = task.seed;
    env.transition = r312_transition;
    env.score = r312_score;
    env.ctx = &counter;

    lls::Config lls_cfg;
    lls_cfg.method =
        (arm == Mechanism::LatentBeam) ? lls::Method::BeamRecombine : lls::Method::GreedyBeam;
    lls_cfg.seed = config.seed;
    lls_cfg.beam_width = 4u;
    lls_cfg.max_loops =
        std::min(config.max_loops, std::min(config.eval_budget, lls::kHardMaxLoops));
    lls_cfg.max_evaluations = config.eval_budget;
    lls_cfg.max_bytes = 0u;
    lls_cfg.perturb_per_parent = 2u;
    lls_cfg.max_restarts = (arm == Mechanism::LatentBeam) ? 2u : 0u;
    lls_cfg.restart_patience = 2u;
    lls_cfg.stagnation_patience = 6u;
    lls_cfg.adaptive_halt = true;
    lls_cfg.enable_recombination = (arm == Mechanism::LatentBeam);
    lls_cfg.enable_restart = (arm == Mechanism::LatentBeam);
    lls_cfg.recombination_top_k = 3u;
    lls_cfg.halt_residual_tol = config.residual_tol;
    lls_cfg.divergence_norm = 1.0e6;
    lls_cfg.max_norm_ratio = 16.0;
    lls_cfg.require_verifier = false;

    const lls::Receipt receipt = lls::run(env, lls_cfg);
    out.arm_evaluations = counter.calls;
    out.self_reported_evaluations = receipt.evaluations;
    out.loop_iterations = receipt.loops_completed;
    out.initial_residual = receipt.initial_residual;
    out.final_residual = receipt.final_residual;
    out.best_residual = receipt.final_residual;
    out.final_state = receipt.final_state;
    if (out.final_state.size() != task.dim || !finite_vec(out.final_state)) {
        out.final_state.clear();
        out.final_residual = std::numeric_limits<double>::quiet_NaN();
        out.best_residual = std::numeric_limits<double>::quiet_NaN();
    }
    out.converged = receipt.converged;
    out.diverged = receipt.status == lls::Status::RedDiverged || counter.diverged;
    out.status = map_r312_status(receipt.status, counter);
    std::string verify_error;
    out.receipt_verified = lls::verify_receipt(receipt, env, lls_cfg, &verify_error);
    out.arm_receipt_sha256 = receipt.receipt_sha256;
    if (!out.receipt_verified && out.status == RunStatus::Ok) {
        out.status = RunStatus::RedTamper;
    }
    out.state_bytes = 6u * task.dim * sizeof(double);
    return out;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

ArmOutcome run_arm(const Task & task, Mechanism arm, const Config & config) {
    switch (arm) {
        case Mechanism::PlainFixedCount:
            return run_plain(task, config.eval_budget, config.max_loops,
                             config.residual_tol, true);
        case Mechanism::PlainRecursive:
            return run_plain(task, config.eval_budget, config.max_loops,
                             config.residual_tol, false);
        case Mechanism::BanachDamped:
        case Mechanism::HeunRk2:
        case Mechanism::Anderson:
        case Mechanism::Nesterov:
        case Mechanism::DormandPrince:
            if (!config.include_r308) {
                ArmOutcome out;
                out.status = RunStatus::NoDataUnavailable;
                return out;
            }
            return run_r308(task, arm, config);
        case Mechanism::MultiTimescaleMemory:
            return run_multi_timescale(task, config.eval_budget, config.max_loops,
                                       config.residual_tol, MtFlags{true, false, false});
        case Mechanism::MultiTimescalePhase:
            return run_multi_timescale(task, config.eval_budget, config.max_loops,
                                       config.residual_tol, MtFlags{false, true, false});
        case Mechanism::MultiTimescaleFloquet:
            return run_multi_timescale(task, config.eval_budget, config.max_loops,
                                       config.residual_tol, MtFlags{true, true, true});
        case Mechanism::LatentBeam:
        case Mechanism::LatentGreedy:
            if (!config.include_r312) {
                ArmOutcome out;
                out.status = RunStatus::NoDataUnavailable;
                return out;
            }
            return run_r312(task, arm, config);
    }
    ArmOutcome out;
    out.status = RunStatus::NoDataInvalidConfig;
    return out;
}

// ===========================================================================
// One benchmark cell (with optional determinism replay)
// ===========================================================================

RunRecord run_cell(const Task & task, Mechanism arm, const Config & config) {
    const auto start = std::chrono::steady_clock::now();
    ArmOutcome outcome = run_arm(task, arm, config);
    const auto stop = std::chrono::steady_clock::now();

    RunRecord record;
    record.family = task.family;
    record.arm = arm;
    record.task_name = task.name;
    record.arm_name = mechanism_name(arm);
    record.task_seed = task.seed;
    record.dim = task.dim;
    record.status = outcome.status;
    record.reason = status_token(outcome.status);
    record.arm_evaluations = outcome.arm_evaluations;
    record.self_reported_evaluations = outcome.self_reported_evaluations;
    record.loop_iterations = outcome.loop_iterations;
    record.accepted_steps = outcome.accepted_steps;
    record.rejected_steps = outcome.rejected_steps;
    record.fallback_count = outcome.fallback_count;
    record.initial_residual = outcome.initial_residual;
    record.final_residual = outcome.final_residual;
    record.best_residual = outcome.best_residual;
    record.state_bytes = outcome.state_bytes;
    record.logical_bytes =
        outcome.arm_evaluations * 2u * static_cast<uint64_t>(task.dim) * sizeof(double);
    record.converged = outcome.final_state.size() == task.dim &&
                       finite_d(outcome.final_residual) &&
                       outcome.final_residual <= task.residual_tol &&
                       !status_red(outcome.status);
    record.diverged = outcome.diverged || outcome.status == RunStatus::RedDiverged;
    record.receipt_verified = outcome.receipt_verified;
    record.arm_receipt_sha256 = outcome.arm_receipt_sha256;
    record.wall_ms =
        std::chrono::duration<double, std::milli>(stop - start).count();

    if (outcome.final_state.size() == task.dim && finite_vec(outcome.final_state)) {
        record.task_error =
            task_error(task, outcome.final_state, outcome.final_residual);
    } else {
        record.task_error = std::numeric_limits<double>::quiet_NaN();
    }
    record.solved = record.converged && finite_d(record.task_error) &&
                    record.task_error <= task.target_tol &&
                    !status_red(record.status);

    if (config.determinism_check) {
        const ArmOutcome replay = run_arm(task, arm, config);
        const bool same =
            replay.status == outcome.status &&
            replay.arm_evaluations == outcome.arm_evaluations &&
            replay.loop_iterations == outcome.loop_iterations &&
            same_bits(replay.initial_residual, outcome.initial_residual) &&
            same_bits(replay.final_residual, outcome.final_residual) &&
            same_vec(replay.final_state, outcome.final_state) &&
            replay.arm_receipt_sha256 == outcome.arm_receipt_sha256;
        record.deterministic = same;
        if (!same) {
            record.status = RunStatus::RedDeterminism;
            record.reason = status_token(record.status);
            record.solved = false;
        }
    }
    return record;
}

// ===========================================================================
// Ranking, Pareto fronts and matched controls
// ===========================================================================

struct RankKey {
    int solved_rank = 1;
    double error = std::numeric_limits<double>::infinity();
    uint64_t evaluations = std::numeric_limits<uint64_t>::max();
    uint32_t arm = 0;
};

bool rank_less(const RankKey & a, const RankKey & b) noexcept {
    if (a.solved_rank != b.solved_rank) return a.solved_rank < b.solved_rank;
    if (a.error != b.error) return a.error < b.error;
    if (a.evaluations != b.evaluations) return a.evaluations < b.evaluations;
    return a.arm < b.arm;
}

RankKey rank_key(const RunRecord & r, uint32_t arm_index) {
    RankKey key;
    key.solved_rank = r.solved ? 0 : 1;
    key.error = finite_d(r.task_error) ? r.task_error : std::numeric_limits<double>::infinity();
    key.evaluations = r.arm_evaluations;
    key.arm = arm_index;
    return key;
}

template <typename CostFn>
std::vector<Mechanism> pareto_front(const std::vector<const RunRecord *> & records,
                                   CostFn cost) {
    std::vector<Mechanism> front;
    for (const RunRecord * r : records) {
        if (!finite_d(r->task_error)) continue;
        const uint64_t ci = cost(*r);
        bool dominated = false;
        for (const RunRecord * o : records) {
            if (o == r || !finite_d(o->task_error)) continue;
            const uint64_t cj = cost(*o);
            const bool no_worse = cj <= ci && o->task_error <= r->task_error;
            const bool strictly_better = cj < ci || o->task_error < r->task_error;
            if (no_worse && strictly_better) {
                dominated = true;
                break;
            }
        }
        if (!dominated) front.push_back(r->arm);
    }
    return front;
}

const RunRecord * find_record(const std::vector<const RunRecord *> & records, Mechanism arm) {
    for (const RunRecord * r : records) {
        if (r->arm == arm) return r;
    }
    return nullptr;
}

ComparisonOutcome compare_records(const RunRecord & arm, const RunRecord & control) {
    const bool arm_finite = finite_d(arm.task_error);
    const bool control_finite = finite_d(control.task_error);
    if (!arm_finite && !control_finite) return ComparisonOutcome::NoEvidence;

    auto better = [](const RunRecord & a, const RunRecord & b) {
        if (a.solved != b.solved) return a.solved;
        const double ae = finite_d(a.task_error) ? a.task_error : std::numeric_limits<double>::infinity();
        const double be = finite_d(b.task_error) ? b.task_error : std::numeric_limits<double>::infinity();
        return ae + kParityEpsilon * (1.0 + std::fabs(be)) < be;
    };
    if (better(arm, control)) return ComparisonOutcome::Win;
    if (better(control, arm)) return ComparisonOutcome::Loss;
    return ComparisonOutcome::Parity;
}

struct ControlPair {
    Mechanism arm;
    Mechanism control;
};

const std::vector<ControlPair> & control_pairs() {
    static const std::vector<ControlPair> pairs = {
        {Mechanism::BanachDamped, Mechanism::PlainFixedCount},
        {Mechanism::HeunRk2, Mechanism::PlainFixedCount},
        {Mechanism::Anderson, Mechanism::PlainFixedCount},
        {Mechanism::Nesterov, Mechanism::PlainFixedCount},
        {Mechanism::DormandPrince, Mechanism::PlainFixedCount},
        {Mechanism::MultiTimescaleMemory, Mechanism::PlainFixedCount},
        {Mechanism::MultiTimescalePhase, Mechanism::PlainFixedCount},
        {Mechanism::MultiTimescaleFloquet, Mechanism::MultiTimescaleMemory},
        {Mechanism::LatentGreedy, Mechanism::PlainFixedCount},
        {Mechanism::LatentBeam, Mechanism::LatentGreedy},
    };
    return pairs;
}

FamilySummary summarize_family(TaskFamily family, const std::string & task_name,
                               const std::vector<const RunRecord *> & records) {
    FamilySummary summary;
    summary.family = family;
    summary.task_name = task_name;

    std::vector<RankKey> keys;
    keys.reserve(records.size());
    for (uint32_t i = 0; i < records.size(); ++i) keys.push_back(rank_key(*records[i], i));
    std::sort(keys.begin(), keys.end(), rank_less);
    for (const RankKey & key : keys) {
        summary.ranking.push_back(records[key.arm]->arm);
    }
    summary.any_solved = false;
    for (const RunRecord * r : records) {
        if (r->solved) summary.any_solved = true;
    }
    summary.all_failed = !summary.any_solved;
    if (!keys.empty() && finite_d(keys.front().error)) {
        summary.best_arm = records[keys.front().arm]->arm_name;
        summary.best_error = keys.front().error;
    }
    summary.pareto = pareto_front(records, [](const RunRecord & r) { return r.arm_evaluations; });
    summary.pareto_bytes = pareto_front(records, [](const RunRecord & r) { return r.state_bytes; });

    for (const ControlPair & pair : control_pairs()) {
        const RunRecord * arm = find_record(records, pair.arm);
        const RunRecord * control = find_record(records, pair.control);
        if (arm == nullptr || control == nullptr) continue;
        MatchedControl comparison;
        comparison.arm = pair.arm;
        comparison.control = pair.control;
        comparison.outcome = compare_records(*arm, *control);
        comparison.arm_error = arm->task_error;
        comparison.control_error = control->task_error;
        comparison.arm_solved = arm->solved;
        comparison.control_solved = control->solved;
        comparison.delta_error =
            (finite_d(arm->task_error) && finite_d(control->task_error))
                ? arm->task_error - control->task_error
                : std::numeric_limits<double>::quiet_NaN();
        summary.controls.push_back(comparison);
        if (!mechanism_is_control(pair.arm) &&
            (comparison.outcome == ComparisonOutcome::Loss ||
             comparison.outcome == ComparisonOutcome::Parity)) {
            summary.honest_negatives.push_back(pair.arm);
        }
    }
    return summary;
}

// ===========================================================================
// Canonical JSON body
// ===========================================================================

void append_field(std::string & out, bool & first, std::string_view key,
                  const std::string & value) {
    if (!first) out += ',';
    first = false;
    out += json_escape(key);
    out += ':';
    out += value;
}

std::string report_body(const Report & report) {
    std::string out = "{";
    bool first = true;
    append_field(out, first, "schema_version", json_u64(report.schema_version));
    append_field(out, first, "synthetic", json_bool(report.synthetic));
    append_field(out, first, "execution_class", json_escape(report.execution_class));
    append_field(out, first, "claim", json_escape(report.claim));
    append_field(out, first, "boundary", json_escape(report.boundary));
    append_field(out, first, "wall_time_informational", json_bool(true));
    append_field(out, first, "status", json_escape(status_token(report.status)));
    append_field(out, first, "status_id", json_i64(static_cast<int64_t>(report.status)));
    append_field(out, first, "reason", json_escape(report.reason));

    {
        std::string cfg = "{";
        bool cf = true;
        append_field(cfg, cf, "dim", json_u64(report.config.dim));
        append_field(cfg, cf, "seed", json_u64(report.config.seed));
        append_field(cfg, cf, "eval_budget", json_u64(report.config.eval_budget));
        append_field(cfg, cf, "max_loops", json_u64(report.config.max_loops));
        append_field(cfg, cf, "residual_tol", json_metric(report.config.residual_tol));
        append_field(cfg, cf, "determinism_check", json_bool(report.config.determinism_check));
        append_field(cfg, cf, "include_r308", json_bool(report.config.include_r308));
        append_field(cfg, cf, "include_r312", json_bool(report.config.include_r312));
        cfg += '}';
        append_field(out, first, "config", cfg);
    }

    {
        std::string tasks = "[";
        for (size_t i = 0; i < report.resolved_tasks.size(); ++i) {
            if (i > 0) tasks += ',';
            tasks += json_escape(task_family_name(report.resolved_tasks[i]));
        }
        tasks += ']';
        append_field(out, first, "resolved_tasks", tasks);
    }
    {
        std::string arms = "[";
        for (size_t i = 0; i < report.resolved_arms.size(); ++i) {
            if (i > 0) arms += ',';
            arms += json_escape(mechanism_name(report.resolved_arms[i]));
        }
        arms += ']';
        append_field(out, first, "resolved_arms", arms);
    }
    {
        std::string notes = "[";
        for (size_t i = 0; i < report.adapter_notes.size(); ++i) {
            if (i > 0) notes += ',';
            notes += json_escape(report.adapter_notes[i]);
        }
        notes += ']';
        append_field(out, first, "adapter_notes", notes);
    }

    {
        std::string runs = "[";
        for (size_t i = 0; i < report.runs.size(); ++i) {
            const RunRecord & r = report.runs[i];
            if (i > 0) runs += ',';
            std::string o = "{";
            bool f = true;
            append_field(o, f, "task", json_escape(r.task_name));
            append_field(o, f, "family_id", json_i64(static_cast<int64_t>(r.family)));
            append_field(o, f, "arm", json_escape(r.arm_name));
            append_field(o, f, "arm_id", json_i64(static_cast<int64_t>(r.arm)));
            append_field(o, f, "task_seed", json_u64(r.task_seed));
            append_field(o, f, "dim", json_u64(r.dim));
            append_field(o, f, "status", json_escape(status_token(r.status)));
            append_field(o, f, "status_id", json_i64(static_cast<int64_t>(r.status)));
            append_field(o, f, "reason", json_escape(r.reason));
            append_field(o, f, "arm_evaluations", json_u64(r.arm_evaluations));
            append_field(o, f, "self_reported_evaluations", json_u64(r.self_reported_evaluations));
            append_field(o, f, "loop_iterations", json_u64(r.loop_iterations));
            append_field(o, f, "accepted_steps", json_u64(r.accepted_steps));
            append_field(o, f, "rejected_steps", json_u64(r.rejected_steps));
            append_field(o, f, "fallback_count", json_u64(r.fallback_count));
            append_field(o, f, "logical_bytes", json_u64(r.logical_bytes));
            append_field(o, f, "state_bytes", json_u64(r.state_bytes));
            append_field(o, f, "initial_residual", json_metric(r.initial_residual));
            append_field(o, f, "final_residual", json_metric(r.final_residual));
            append_field(o, f, "best_residual", json_metric(r.best_residual));
            append_field(o, f, "task_error", json_metric(r.task_error));
            append_field(o, f, "converged", json_bool(r.converged));
            append_field(o, f, "solved", json_bool(r.solved));
            append_field(o, f, "diverged", json_bool(r.diverged));
            append_field(o, f, "deterministic", json_bool(r.deterministic));
            append_field(o, f, "receipt_verified", json_bool(r.receipt_verified));
            append_field(o, f, "arm_receipt_sha256", json_escape(r.arm_receipt_sha256));
            o += '}';
            runs += o;
        }
        runs += ']';
        append_field(out, first, "runs", runs);
    }

    {
        std::string families = "[";
        for (size_t i = 0; i < report.families.size(); ++i) {
            const FamilySummary & s = report.families[i];
            if (i > 0) families += ',';
            std::string o = "{";
            bool f = true;
            append_field(o, f, "task", json_escape(s.task_name));
            append_field(o, f, "family_id", json_i64(static_cast<int64_t>(s.family)));
            append_field(o, f, "any_solved", json_bool(s.any_solved));
            append_field(o, f, "all_failed", json_bool(s.all_failed));
            append_field(o, f, "best_arm", json_escape(s.best_arm));
            append_field(o, f, "best_error", json_metric(s.best_error));
            {
                std::string arr = "[";
                for (size_t k = 0; k < s.ranking.size(); ++k) {
                    if (k > 0) arr += ',';
                    arr += json_escape(mechanism_name(s.ranking[k]));
                }
                arr += ']';
                append_field(o, f, "ranking", arr);
            }
            {
                std::string arr = "[";
                for (size_t k = 0; k < s.pareto.size(); ++k) {
                    if (k > 0) arr += ',';
                    arr += json_escape(mechanism_name(s.pareto[k]));
                }
                arr += ']';
                append_field(o, f, "pareto_eval_error", arr);
            }
            {
                std::string arr = "[";
                for (size_t k = 0; k < s.pareto_bytes.size(); ++k) {
                    if (k > 0) arr += ',';
                    arr += json_escape(mechanism_name(s.pareto_bytes[k]));
                }
                arr += ']';
                append_field(o, f, "pareto_bytes_error", arr);
            }
            {
                std::string arr = "[";
                for (size_t k = 0; k < s.controls.size(); ++k) {
                    const MatchedControl & c = s.controls[k];
                    if (k > 0) arr += ',';
                    std::string e = "{";
                    bool ef = true;
                    append_field(e, ef, "arm", json_escape(mechanism_name(c.arm)));
                    append_field(e, ef, "control", json_escape(mechanism_name(c.control)));
                    append_field(e, ef, "outcome", json_escape(comparison_outcome_name(c.outcome)));
                    append_field(e, ef, "arm_error", json_metric(c.arm_error));
                    append_field(e, ef, "control_error", json_metric(c.control_error));
                    append_field(e, ef, "delta_error", json_metric(c.delta_error));
                    append_field(e, ef, "arm_solved", json_bool(c.arm_solved));
                    append_field(e, ef, "control_solved", json_bool(c.control_solved));
                    e += '}';
                    arr += e;
                }
                arr += ']';
                append_field(o, f, "matched_controls", arr);
            }
            {
                std::string arr = "[";
                for (size_t k = 0; k < s.honest_negatives.size(); ++k) {
                    if (k > 0) arr += ',';
                    arr += json_escape(mechanism_name(s.honest_negatives[k]));
                }
                arr += ']';
                append_field(o, f, "honest_negatives", arr);
            }
            o += '}';
            families += o;
        }
        families += ']';
        append_field(out, first, "families", families);
    }

    {
        std::string summary = "{";
        bool f = true;
        append_field(summary, f, "runs", json_u64(report.runs.size()));
        append_field(summary, f, "solved_runs", json_u64(report.solved_runs));
        append_field(summary, f, "ok_runs", json_u64(report.ok_runs));
        append_field(summary, f, "nodata_runs", json_u64(report.nodata_runs));
        append_field(summary, f, "red_runs", json_u64(report.red_runs));
        append_field(summary, f, "deterministic", json_bool(report.deterministic));
        summary += '}';
        append_field(out, first, "summary", summary);
    }
    out += '}';
    return out;
}

} // namespace

// ===========================================================================
// Public metadata
// ===========================================================================

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "Classical CPU deterministic benchmark over synthetic fixed-point tasks; "
           "no quantum algorithm, quantum speedup or physical-time claim.";
}

const char * boundary_notice() noexcept {
    return "SYNTHETIC tasks only; classical CPU arithmetic; no live-model accuracy, "
           "quantum, time-crystal or plasma claim. Phase/Floquet name ordinary periodic "
           "oscillator mathematics in a dispatch cadence.";
}

const char * task_family_name(TaskFamily family) noexcept {
    switch (family) {
        case TaskFamily::Contraction: return "contraction";
        case TaskFamily::IllConditioned: return "ill-conditioned";
        case TaskFamily::Oscillatory: return "oscillatory";
        case TaskFamily::AssociativeRecall: return "associative-recall";
        case TaskFamily::LongHorizonRetention: return "long-horizon-retention";
        case TaskFamily::OptimizationLocalMin: return "optimization-local-min";
        case TaskFamily::UnimodalParity: return "unimodal-parity";
        case TaskFamily::DivergentTrap: return "divergent-trap";
    }
    return "unknown";
}

bool task_family_from_name(std::string_view name, TaskFamily & out) noexcept {
    for (uint32_t i = 0; i < kTaskFamilyCount; ++i) {
        const TaskFamily f = static_cast<TaskFamily>(i);
        if (name == task_family_name(f)) {
            out = f;
            return true;
        }
    }
    return false;
}

const char * mechanism_name(Mechanism arm) noexcept {
    switch (arm) {
        case Mechanism::PlainFixedCount: return "plain-fixed-count";
        case Mechanism::PlainRecursive: return "plain-recursive";
        case Mechanism::BanachDamped: return "banach-damped";
        case Mechanism::HeunRk2: return "heun-rk2";
        case Mechanism::Anderson: return "anderson";
        case Mechanism::Nesterov: return "nesterov";
        case Mechanism::DormandPrince: return "dopri5";
        case Mechanism::MultiTimescaleMemory: return "mt-memory";
        case Mechanism::MultiTimescalePhase: return "mt-phase";
        case Mechanism::MultiTimescaleFloquet: return "mt-floquet";
        case Mechanism::LatentBeam: return "latent-beam";
        case Mechanism::LatentGreedy: return "latent-greedy";
    }
    return "unknown";
}

bool mechanism_from_name(std::string_view name, Mechanism & out) noexcept {
    for (uint32_t i = 0; i < kMechanismCount; ++i) {
        const Mechanism m = static_cast<Mechanism>(i);
        if (name == mechanism_name(m)) {
            out = m;
            return true;
        }
    }
    return false;
}

bool mechanism_is_control(Mechanism arm) noexcept {
    return arm == Mechanism::PlainFixedCount || arm == Mechanism::PlainRecursive;
}

const char * comparison_outcome_name(ComparisonOutcome outcome) noexcept {
    switch (outcome) {
        case ComparisonOutcome::Win: return "WIN";
        case ComparisonOutcome::Parity: return "PARITY";
        case ComparisonOutcome::Loss: return "LOSS";
        case ComparisonOutcome::NoEvidence: return "NO-EVIDENCE";
    }
    return "NO-EVIDENCE";
}

// ===========================================================================
// Status API
// ===========================================================================

const char * status_token(RunStatus status) noexcept {
    switch (status) {
        case RunStatus::Ok: return "OK";
        case RunStatus::NoDataInvalidConfig: return "NODATA:invalid-config";
        case RunStatus::NoDataUnavailable: return "NODATA:module-unavailable";
        case RunStatus::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
        case RunStatus::NoDataOperatorError: return "NODATA:operator-error";
        case RunStatus::RedNonFinite: return "RED:non-finite";
        case RunStatus::RedDiverged: return "RED:diverged";
        case RunStatus::RedStalled: return "RED:stalled";
        case RunStatus::RedTamper: return "RED:tamper";
        case RunStatus::RedDeterminism: return "RED:non-deterministic";
    }
    return "NODATA:unknown-status";
}

bool status_ok(RunStatus status) noexcept { return status == RunStatus::Ok; }

bool status_nodata(RunStatus status) noexcept {
    return static_cast<int32_t>(status) < 0;
}

bool status_red(RunStatus status) noexcept {
    return static_cast<int32_t>(status) >= 10;
}

// ===========================================================================
// Config
// ===========================================================================

Config default_config() noexcept { return Config{}; }

bool validate_config(const Config & config, std::string * reason) noexcept {
    auto reject = [&](const char * why) {
        if (reason != nullptr) *reason = why;
        return false;
    };
    if (reason != nullptr) reason->clear();
    if (config.dim < 4u || config.dim > kHardMaxDim) return reject("dim-range");
    if (config.dim % 2u != 0u) return reject("dim-not-even");
    if (config.eval_budget == 0u || config.eval_budget > kHardMaxBudget) {
        return reject("eval-budget-range");
    }
    if (config.max_loops == 0u || config.max_loops > kHardMaxLoops) {
        return reject("max-loops-range");
    }
    if (!std::isfinite(config.residual_tol) || config.residual_tol <= 0.0) {
        return reject("residual-tol");
    }
    for (TaskFamily f : config.tasks) {
        const int32_t v = static_cast<int32_t>(f);
        if (v < 0 || v >= static_cast<int32_t>(kTaskFamilyCount)) return reject("task-enum");
    }
    for (Mechanism m : config.arms) {
        const int32_t v = static_cast<int32_t>(m);
        if (v < 0 || v >= static_cast<int32_t>(kMechanismCount)) return reject("arm-enum");
    }
    return true;
}

// ===========================================================================
// Benchmark driver
// ===========================================================================

Report run_benchmark(const Config & config) {
    Report report;
    report.config = config;
    report.claim = claim();
    report.boundary = boundary_notice();
    report.adapter_notes = {
        "r308: cyber_llama::implicit_loop::solve_vector is called directly for the "
        "banach-damped/heun-rk2/anderson/nesterov/dopri5 arms.",
        "r312: cyber_llama::latent_loop_search::run is called directly for the "
        "latent-beam/latent-greedy arms.",
        "r310: the Engine API is a token-sequence processor with its own weights, not a "
        "fixed-point solver over an arbitrary F; the multi-timescale arms are local "
        "adapters following documented phase/memory/Floquet semantics and reusing "
        "mtl::pattern_vector as a deterministic fixture.",
        "plain-fixed-count/plain-recursive are local matched controls.",
        "all tasks are SYNTHETIC; classical CPU only; wall time is informational and "
        "excluded from the canonical receipt.",
    };

    std::string why;
    if (!validate_config(config, &why)) {
        report.status = RunStatus::NoDataInvalidConfig;
        report.reason = status_token(report.status);
        report.deterministic = true;
        report.receipt_sha256 = compute_receipt_sha256(report);
        return report;
    }

    report.resolved_tasks = config.tasks.empty()
                                ? std::vector<TaskFamily>{TaskFamily::Contraction,
                                                          TaskFamily::IllConditioned,
                                                          TaskFamily::Oscillatory,
                                                          TaskFamily::AssociativeRecall,
                                                          TaskFamily::LongHorizonRetention,
                                                          TaskFamily::OptimizationLocalMin,
                                                          TaskFamily::UnimodalParity,
                                                          TaskFamily::DivergentTrap}
                                : config.tasks;
    report.resolved_arms = config.arms.empty()
                               ? std::vector<Mechanism>{Mechanism::PlainFixedCount,
                                                        Mechanism::PlainRecursive,
                                                        Mechanism::BanachDamped,
                                                        Mechanism::HeunRk2,
                                                        Mechanism::Anderson,
                                                        Mechanism::Nesterov,
                                                        Mechanism::DormandPrince,
                                                        Mechanism::MultiTimescaleMemory,
                                                        Mechanism::MultiTimescalePhase,
                                                        Mechanism::MultiTimescaleFloquet,
                                                        Mechanism::LatentBeam,
                                                        Mechanism::LatentGreedy}
                               : config.arms;

    report.status = RunStatus::Ok;
    report.reason = status_token(report.status);
    report.deterministic = true;
    double wall_ms = 0.0;

    for (TaskFamily family : report.resolved_tasks) {
        const Task task = make_task(family, config.dim, config.seed);
        std::vector<const RunRecord *> family_records;
        report.runs.reserve(report.runs.size() + report.resolved_arms.size());
        for (Mechanism arm : report.resolved_arms) {
            RunRecord record = run_cell(task, arm, config);
            wall_ms += record.wall_ms;
            if (!record.deterministic) report.deterministic = false;
            switch (record.status) {
                case RunStatus::Ok: ++report.ok_runs; break;
                case RunStatus::NoDataInvalidConfig:
                case RunStatus::NoDataUnavailable:
                case RunStatus::NoDataBudgetExhausted:
                case RunStatus::NoDataOperatorError: ++report.nodata_runs; break;
                default:
                    if (status_red(record.status)) {
                        ++report.red_runs;
                    } else {
                        ++report.nodata_runs;
                    }
                    break;
            }
            if (record.solved) ++report.solved_runs;
            report.runs.push_back(std::move(record));
        }
        for (const RunRecord & r : report.runs) {
            if (r.family == family) family_records.push_back(&r);
        }
        report.families.push_back(
            summarize_family(family, task.name, family_records));
    }

    report.wall_ms = wall_ms;
    report.receipt_sha256 = compute_receipt_sha256(report);
    return report;
}

// ===========================================================================
// Receipt / JSON API
// ===========================================================================

std::string canonical_report_json(const Report & report) {
    std::string body = report_body(report);
    if (body.empty() || body.back() != '}') return body;
    body.pop_back();
    body += ",\"receipt_sha256\":";
    body += json_escape(report.receipt_sha256);
    body += '}';
    return body;
}

std::string compute_receipt_sha256(const Report & report) {
    return sha256_hex(report_body(report));
}

bool verify_report(const Report & report, std::string * error) noexcept {
    auto reject = [&](const char * detail) {
        if (error != nullptr) *error = std::string("RED:tampered:") + detail;
        return false;
    };
    if (error != nullptr) error->clear();
    if (report.schema_version != kSchemaVersion) return reject("schema");
    if (!report.synthetic) return reject("synthetic-label");
    if (report.execution_class != execution_class()) return reject("execution-class");
    if (report.reason != status_token(report.status)) return reject("status-reason");
    if (!is_sha256_hex(report.receipt_sha256)) return reject("digest-shape");
    if (sha256_hex(report_body(report)) != report.receipt_sha256) {
        return reject("receipt-digest");
    }
    if (report.status == RunStatus::Ok) {
        const size_t expected = report.resolved_tasks.size() * report.resolved_arms.size();
        if (report.runs.size() != expected) return reject("run-count");
        if (report.families.size() != report.resolved_tasks.size()) {
            return reject("family-count");
        }
        for (const RunRecord & r : report.runs) {
            if (r.reason != status_token(r.status)) return reject("run-status-reason");
            if (r.solved && !r.converged) return reject("solved-without-convergence");
            if (r.solved && status_red(r.status)) return reject("solved-on-red");
            if (!r.deterministic && report.deterministic) {
                return reject("determinism-flag");
            }
        }
        uint32_t ok = 0, nodata = 0, red = 0, solved = 0;
        for (const RunRecord & r : report.runs) {
            if (r.status == RunStatus::Ok) {
                ++ok;
            } else if (status_red(r.status)) {
                ++red;
            } else {
                ++nodata;
            }
            if (r.solved) ++solved;
        }
        if (ok != report.ok_runs || nodata != report.nodata_runs ||
            red != report.red_runs || solved != report.solved_runs) {
            return reject("summary-counters");
        }
    } else if (!report.runs.empty()) {
        return reject("runs-on-nodata");
    }
    return true;
}

} // namespace loop_bench
} // namespace cyber_llama
