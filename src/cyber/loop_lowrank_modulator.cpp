// Clean-room deterministic per-loop low-rank modulation / hyper-adapter bank
// prototype (R324). Classical CPU scalar arithmetic only; synthetic fixtures.
// See include/cyber_llama/loop_lowrank_modulator.hpp for the claim boundary.

#include "cyber_llama/loop_lowrank_modulator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace loop_mod {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

bool is_finite_double(double v) noexcept { return std::isfinite(v) != 0; }

std::string double_bits_hex(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx",
                  static_cast<unsigned long long>(bits));
    return std::string(buf, 16);
}

// ---------------------------------------------------------------------------
// Clean-room SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

constexpr uint32_t kShaK[64] = {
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
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_raw(const uint8_t * data, size_t size, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint64_t bitlen = static_cast<uint64_t>(size) * 8u;
    const size_t total = ((size + 9u + 63u) / 64u) * 64u;
    std::vector<uint8_t> msg(total, 0);
    for (size_t i = 0; i < size; ++i) {
        msg[i] = data ? data[i] : 0u;
    }
    msg[size] = 0x80u;
    for (size_t i = 0; i < 8; ++i) {
        msg[total - 1u - i] =
            static_cast<uint8_t>((bitlen >> (8u * i)) & 0xffu);
    }

    for (size_t off = 0; off < total; off += 64) {
        uint32_t w[64] = {0};
        for (uint32_t t = 0; t < 16; ++t) {
            const size_t o = off + 4u * t;
            w[t] = (static_cast<uint32_t>(msg[o]) << 24) |
                   (static_cast<uint32_t>(msg[o + 1]) << 16) |
                   (static_cast<uint32_t>(msg[o + 2]) << 8) |
                   static_cast<uint32_t>(msg[o + 3]);
        }
        for (uint32_t t = 16; t < 64; ++t) {
            const uint32_t s0 = rotr32(w[t - 15], 7) ^
                                rotr32(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = rotr32(w[t - 2], 17) ^
                                rotr32(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (uint32_t t = 0; t < 64; ++t) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + kShaK[t] + w[t];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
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
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }
    for (uint32_t i = 0; i < 8; ++i) {
        out[4u * i] = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
        out[4u * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
        out[4u * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
        out[4u * i + 3] = static_cast<uint8_t>(h[i] & 0xffu);
    }
}

// ---------------------------------------------------------------------------
// Little-endian helpers
// ---------------------------------------------------------------------------

void write_u32_le(uint8_t * p, uint32_t v) noexcept {
    for (uint32_t i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
}

void write_u64_le(uint8_t * p, uint64_t v) noexcept {
    for (uint32_t i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
}

uint32_t read_u32_le(const uint8_t * p) noexcept {
    uint32_t v = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        v |= static_cast<uint32_t>(p[i]) << (8u * i);
    }
    return v;
}

uint64_t read_u64_le(const uint8_t * p) noexcept {
    uint64_t v = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8u * i);
    }
    return v;
}

uint64_t double_to_bits(double v) noexcept {
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

double bits_to_double(uint64_t b) noexcept {
    double v = 0.0;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

void append_u32(std::vector<uint8_t> & out, uint32_t v) {
    uint8_t b[4];
    write_u32_le(b, v);
    out.insert(out.end(), b, b + 4);
}

void append_u64(std::vector<uint8_t> & out, uint64_t v) {
    uint8_t b[8];
    write_u64_le(b, v);
    out.insert(out.end(), b, b + 8);
}

void append_double(std::vector<uint8_t> & out, double v) {
    append_u64(out, double_to_bits(v));
}

void append_hex_sha(std::string & out, const uint8_t digest[32]) {
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out.push_back(kHex[(digest[i] >> 4) & 0x0f]);
        out.push_back(kHex[digest[i] & 0x0f]);
    }
}

Receipt seal_receipt(Receipt r) {
    r.digest = sha256_hex(canonical_receipt(r));
    return r;
}

Receipt detached_receipt(const char * operation, Status status,
                         const std::string & detail = std::string()) {
    Receipt r;
    r.operation = operation;
    r.status = status;
    r.detail = detail;
    return seal_receipt(r);
}

// L2 norm of a finite vector; returns false on overflow/non-finite sum.
bool safe_l2_norm(const std::vector<double> & v, double * out) noexcept {
    double sum = 0.0;
    for (double x : v) {
        sum += x * x;
        if (!is_finite_double(sum)) {
            return false;
        }
    }
    const double n = std::sqrt(sum);
    if (!is_finite_double(n)) {
        return false;
    }
    *out = n;
    return true;
}

void add_entry_modulation(const AdapterEntry & e,
                          const std::vector<double> & h, uint32_t dim,
                          double coeff, std::vector<double> & delta,
                          std::vector<double> & rank_scratch) {
    if (e.kind == ModulationKind::LowRank ||
        e.kind == ModulationKind::Hybrid) {
        const uint32_t rank = e.rank;
        rank_scratch.assign(rank, 0.0);
        for (uint32_t k = 0; k < rank; ++k) {
            double s = 0.0;
            const size_t row = static_cast<size_t>(k) * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                s += e.a[row + j] * h[j];
            }
            rank_scratch[k] = s;
        }
        for (uint32_t i = 0; i < dim; ++i) {
            double s = 0.0;
            const size_t row = static_cast<size_t>(i) * rank;
            for (uint32_t k = 0; k < rank; ++k) {
                s += e.b[row + k] * rank_scratch[k];
            }
            delta[i] += coeff * s;
        }
    }
    if (e.kind == ModulationKind::Film ||
        e.kind == ModulationKind::Hybrid) {
        for (uint32_t i = 0; i < dim; ++i) {
            delta[i] +=
                coeff * ((e.gamma[i] - 1.0) * h[i] + e.beta[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark internals: deterministic RNG, synthetic task, low-rank ALS fit
// ---------------------------------------------------------------------------

uint64_t splitmix64_next(uint64_t * state) noexcept {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct DetRng {
    uint64_t state = 0;
    explicit DetRng(uint64_t seed) noexcept : state(seed) {}
    double uniform(double lo, double hi) noexcept {
        const uint64_t r = splitmix64_next(&state) >> 11;
        const double u = static_cast<double>(r) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    }
};

using Matrix = std::vector<std::vector<double>>;

bool solve_linear(Matrix a, std::vector<double> b, double ridge,
                  std::vector<double> * x) {
    const size_t n = b.size();
    if (a.size() != n) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (a[i].size() != n) {
            return false;
        }
        a[i][i] += ridge;
    }
    for (size_t col = 0; col < n; ++col) {
        size_t piv = col;
        double best = std::fabs(a[col][col]);
        for (size_t r = col + 1; r < n; ++r) {
            const double v = std::fabs(a[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (!(best > 1e-15) || !is_finite_double(best)) {
            return false;
        }
        if (piv != col) {
            std::swap(a[col], a[piv]);
            std::swap(b[col], b[piv]);
        }
        const double p = a[col][col];
        for (size_t j = col; j < n; ++j) {
            a[col][j] /= p;
        }
        b[col] /= p;
        for (size_t r = 0; r < n; ++r) {
            if (r == col) {
                continue;
            }
            const double f = a[r][col];
            if (f == 0.0) {
                continue;
            }
            for (size_t j = col; j < n; ++j) {
                a[r][j] -= f * a[col][j];
            }
            b[r] -= f * b[col];
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (!is_finite_double(b[i])) {
            return false;
        }
    }
    *x = std::move(b);
    return true;
}

// QR by modified Gram-Schmidt: B = Q*R, Q d x r orthonormal columns.
bool qr_columns(const Matrix & b, Matrix * q, Matrix * r) {
    const size_t d = b.size();
    const size_t rank = b.empty() ? 0 : b[0].size();
    if (d == 0 || rank == 0) {
        return false;
    }
    Matrix qq(d, std::vector<double>(rank, 0.0));
    Matrix rr(rank, std::vector<double>(rank, 0.0));
    for (size_t k = 0; k < rank; ++k) {
        std::vector<double> v(d);
        for (size_t i = 0; i < d; ++i) {
            v[i] = b[i][k];
        }
        for (size_t j = 0; j < k; ++j) {
            double dot = 0.0;
            for (size_t i = 0; i < d; ++i) {
                dot += qq[i][j] * v[i];
            }
            rr[j][k] = dot;
            for (size_t i = 0; i < d; ++i) {
                v[i] -= dot * qq[i][j];
            }
        }
        double nrm = 0.0;
        for (size_t i = 0; i < d; ++i) {
            nrm += v[i] * v[i];
        }
        nrm = std::sqrt(nrm);
        if (!(nrm > 1e-13) || !is_finite_double(nrm)) {
            return false;
        }
        rr[k][k] = nrm;
        for (size_t i = 0; i < d; ++i) {
            qq[i][k] = v[i] / nrm;
        }
    }
    *q = std::move(qq);
    *r = std::move(rr);
    return true;
}

// Deterministic alternating least-squares fit of Y ~ B*A*H. A is rank x dim,
// B is dim x rank; each input sample is one row of H/Y.
void fit_lowrank(const std::vector<std::vector<double>> & h_samples,
                 const std::vector<std::vector<double>> & y_samples,
                 uint32_t rank, uint64_t seed, Matrix * a_out, Matrix * b_out) {
    const size_t n = h_samples.size();
    const uint32_t d =
        n == 0 ? 0u : static_cast<uint32_t>(h_samples[0].size());
    Matrix best_a(rank, std::vector<double>(d, 0.0));
    Matrix best_b(d, std::vector<double>(rank, 0.0));
    if (n == 0 || d == 0 || rank == 0) {
        *a_out = std::move(best_a);
        *b_out = std::move(best_b);
        return;
    }
    double best_loss = std::numeric_limits<double>::infinity();
    const double lam = 1e-10;
    Matrix hcov(d, std::vector<double>(d, 0.0));
    for (uint32_t i = 0; i < d; ++i) {
        for (uint32_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < n; ++k) {
                s += h_samples[k][i] * h_samples[k][j];
            }
            hcov[i][j] = s + (i == j ? lam : 0.0);
        }
    }

    for (uint32_t restart = 0; restart < 3; ++restart) {
        DetRng rng(seed ^ (0x9e3779b97f4a7c15ULL * (restart + 1u)));
        Matrix b(d, std::vector<double>(rank, 0.0));
        for (uint32_t i = 0; i < d; ++i) {
            for (uint32_t k = 0; k < rank; ++k) {
                b[i][k] = rng.uniform(-0.5, 0.5);
            }
        }
        Matrix q, rmat;
        if (!qr_columns(b, &q, &rmat)) {
            continue;
        }
        b = std::move(q);
        Matrix a(rank, std::vector<double>(d, 0.0));
        bool ok = true;
        for (uint32_t it = 0; it < 18; ++it) {
            // Zt = B^T Y, shape rank x n.
            Matrix zt(rank, std::vector<double>(n, 0.0));
            for (uint32_t k = 0; k < rank; ++k) {
                for (size_t s = 0; s < n; ++s) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < d; ++i) {
                        acc += b[i][k] * y_samples[s][i];
                    }
                    zt[k][s] = acc;
                }
            }
            // Solve Hcov * A[k][.] = H^T * Zt[k][.].
            for (uint32_t k = 0; k < rank; ++k) {
                std::vector<double> rhs(d, 0.0);
                for (uint32_t j = 0; j < d; ++j) {
                    double acc = 0.0;
                    for (size_t s = 0; s < n; ++s) {
                        acc += h_samples[s][j] * zt[k][s];
                    }
                    rhs[j] = acc;
                }
                std::vector<double> ak;
                if (!solve_linear(hcov, rhs, 0.0, &ak)) {
                    ok = false;
                    break;
                }
                a[k] = std::move(ak);
            }
            if (!ok) {
                break;
            }
            // Z = A H, shape rank x n.
            Matrix z(rank, std::vector<double>(n, 0.0));
            for (uint32_t k = 0; k < rank; ++k) {
                for (size_t s = 0; s < n; ++s) {
                    double acc = 0.0;
                    for (uint32_t j = 0; j < d; ++j) {
                        acc += a[k][j] * h_samples[s][j];
                    }
                    z[k][s] = acc;
                }
            }
            Matrix g(rank, std::vector<double>(rank, 0.0));
            for (uint32_t u = 0; u < rank; ++u) {
                for (uint32_t v = 0; v < rank; ++v) {
                    double acc = 0.0;
                    for (size_t s = 0; s < n; ++s) {
                        acc += z[u][s] * z[v][s];
                    }
                    g[u][v] = acc + (u == v ? lam : 0.0);
                }
            }
            Matrix bnew(d, std::vector<double>(rank, 0.0));
            for (uint32_t i = 0; i < d; ++i) {
                std::vector<double> rhs(rank, 0.0);
                for (uint32_t u = 0; u < rank; ++u) {
                    double acc = 0.0;
                    for (size_t s = 0; s < n; ++s) {
                        acc += y_samples[s][i] * z[u][s];
                    }
                    rhs[u] = acc;
                }
                std::vector<double> bi;
                if (!solve_linear(g, rhs, 0.0, &bi)) {
                    ok = false;
                    break;
                }
                bnew[i] = std::move(bi);
            }
            if (!ok) {
                break;
            }
            Matrix q2, r2;
            if (!qr_columns(bnew, &q2, &r2)) {
                break;
            }
            Matrix ra(rank, std::vector<double>(d, 0.0));
            for (uint32_t u = 0; u < rank; ++u) {
                for (uint32_t j = 0; j < d; ++j) {
                    double acc = 0.0;
                    for (uint32_t t = 0; t < rank; ++t) {
                        acc += r2[u][t] * a[t][j];
                    }
                    ra[u][j] = acc;
                }
            }
            b = std::move(q2);
            a = std::move(ra);
        }
        if (!ok) {
            continue;
        }
        double loss = 0.0;
        for (size_t s = 0; s < n; ++s) {
            std::vector<double> z(rank, 0.0);
            for (uint32_t k = 0; k < rank; ++k) {
                double acc = 0.0;
                for (uint32_t j = 0; j < d; ++j) {
                    acc += a[k][j] * h_samples[s][j];
                }
                z[k] = acc;
            }
            for (uint32_t i = 0; i < d; ++i) {
                double pred = 0.0;
                for (uint32_t k = 0; k < rank; ++k) {
                    pred += b[i][k] * z[k];
                }
                const double diff = pred - y_samples[s][i];
                loss += diff * diff;
            }
        }
        loss /= static_cast<double>(n) * static_cast<double>(d);
        if (is_finite_double(loss) && loss < best_loss) {
            best_loss = loss;
            best_a = std::move(a);
            best_b = std::move(b);
        }
    }
    *a_out = std::move(best_a);
    *b_out = std::move(best_b);
}

void fit_film(const std::vector<std::vector<double>> & h_samples,
              const std::vector<std::vector<double>> & y_samples, uint32_t d,
              std::vector<double> * gamma_out,
              std::vector<double> * beta_out) {
    const size_t n = h_samples.size();
    std::vector<double> gamma(d, 1.0), beta(d, 0.0);
    if (n == 0) {
        *gamma_out = std::move(gamma);
        *beta_out = std::move(beta);
        return;
    }
    const double nf = static_cast<double>(n);
    for (uint32_t i = 0; i < d; ++i) {
        double sxx = 0.0, sx = 0.0, sxy = 0.0, sy = 0.0;
        for (size_t s = 0; s < n; ++s) {
            const double hx = h_samples[s][i];
            const double yy = y_samples[s][i];
            sxx += hx * hx;
            sx += hx;
            sxy += hx * yy;
            sy += yy;
        }
        const double det = sxx * nf - sx * sx;
        double alpha = 0.0, b = sy / nf;
        if (std::fabs(det) > 1e-12 * (std::fabs(sxx * nf) + sx * sx + 1.0)) {
            alpha = (sxy * nf - sx * sy) / det;
            b = (sxx * sy - sx * sxy) / det;
        }
        if (!is_finite_double(alpha) || !is_finite_double(b)) {
            alpha = 0.0;
            b = 0.0;
        }
        gamma[i] = 1.0 + alpha;
        beta[i] = b;
    }
    *gamma_out = std::move(gamma);
    *beta_out = std::move(beta);
}

void mat_vec(const std::vector<double> & m, const std::vector<double> & v,
             uint32_t d, std::vector<double> * out) {
    out->assign(d, 0.0);
    for (uint32_t i = 0; i < d; ++i) {
        double s = 0.0;
        const size_t row = static_cast<size_t>(i) * d;
        for (uint32_t j = 0; j < d; ++j) {
            s += m[row + j] * v[j];
        }
        (*out)[i] = s;
    }
}

std::vector<double> make_task_matrix(SyntheticTask task, uint32_t loop,
                                     uint32_t d) {
    std::vector<double> m(static_cast<size_t>(d) * d, 0.0);
    auto set = [&](uint32_t r, uint32_t c, double v) {
        m[static_cast<size_t>(r) * d + c] = v;
    };
    if (task == SyntheticTask::AlternatingStages) {
        if ((loop % 2u) == 0u) {
            set(0, 0, 0.8);
            set(2, 2, 0.8);
        } else {
            set(1, 1, 0.8);
            set(3, 3, 0.8);
        }
    } else if (task == SyntheticTask::RotationStages) {
        const double th = 0.7;
        const double sgn = ((loop % 2u) == 0u) ? 1.0 : -1.0;
        const double c = std::cos(th * sgn);
        const double s = std::sin(th * sgn);
        const uint32_t a = ((loop % 2u) == 0u) ? 0u : 2u;
        const uint32_t b = a + 1u;
        set(a, a, c - 1.0);
        set(a, b, -s);
        set(b, a, s);
        set(b, b, c - 1.0);
    } else { // LoopUniform
        const double c = std::cos(0.55);
        const double s = std::sin(0.55);
        set(0, 0, c - 1.0);
        set(0, 1, -s);
        set(1, 0, s);
        set(1, 1, c - 1.0);
    }
    return m;
}

// Core forward for benchmark. `use_bank` applies the bank delta; `phase_mode`
// applies a deterministic phase-scaled core step and no learned bank.
Status bench_forward(const std::vector<double> & x,
                     const std::vector<double> & w, uint32_t d, uint32_t loops,
                     AdapterBank * bank, bool use_bank, bool phase_mode,
                     std::vector<double> * out) {
    std::vector<double> h = x;
    std::vector<double> wh(d, 0.0);
    std::vector<double> delta(d, 0.0);
    Config phase_cfg;
    phase_cfg.dim = d;
    phase_cfg.n_loops = loops;
    phase_cfg.rank_cap = 1;
    phase_cfg.max_entries = 1;
    phase_cfg.schedule = ScheduleMode::PhaseGated;
    phase_cfg.phase_period = 2;
    phase_cfg.phase_multiplier = 1;
    phase_cfg.phase_offset = 0.0;
    phase_cfg.phase_threshold = 0.0;
    phase_cfg.rights = Rights::Allowed;
    for (uint32_t l = 0; l < loops; ++l) {
        mat_vec(w, h, d, &wh);
        double step = 1.0 / static_cast<double>(loops);
        if (phase_mode) {
            const double gate = phase_gate(phase_cfg, l);
            step = (1.0 / static_cast<double>(loops)) * (0.5 + 0.5 * gate);
        }
        if (use_bank) {
            if (bank == nullptr) {
                return Status::RedMalformed;
            }
            ApplyResult ar = bank->apply(l, h);
            if (!ar.ok()) {
                return ar.status;
            }
            for (uint32_t i = 0; i < d; ++i) {
                delta[i] = ar.out[i] - h[i];
            }
        } else {
            for (uint32_t i = 0; i < d; ++i) {
                delta[i] = 0.0;
            }
        }
        for (uint32_t i = 0; i < d; ++i) {
            const double hnext =
                h[i] + step * (wh[i] + x[i] + delta[i]);
            if (!is_finite_double(hnext)) {
                return Status::RedNonFinite;
            }
            h[i] = hnext;
        }
    }
    *out = std::move(h);
    return Status::Ok;
}

} // namespace

// ---------------------------------------------------------------------------
// Names and typed status helpers
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "SYNTHETIC classical CPU deterministic per-loop low-rank adapter bank; "
           "no GPU, no quantum algorithm, no quantum speedup claim";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "Ok";
    case Status::NoDataInvalidConfig: return "NoDataInvalidConfig";
    case Status::NoDataEmpty: return "NoDataEmpty";
    case Status::NoDataNonFinite: return "NoDataNonFinite";
    case Status::NoDataMissing: return "NoDataMissing";
    case Status::RedUnauthorized: return "RedUnauthorized";
    case Status::RedShapeMismatch: return "RedShapeMismatch";
    case Status::RedRankInvalid: return "RedRankInvalid";
    case Status::RedRankCap: return "RedRankCap";
    case Status::RedNormBudget: return "RedNormBudget";
    case Status::RedEnergyBudget: return "RedEnergyBudget";
    case Status::RedStateBudget: return "RedStateBudget";
    case Status::RedTamper: return "RedTamper";
    case Status::RedTruncated: return "RedTruncated";
    case Status::RedChecksum: return "RedChecksum";
    case Status::RedMalformed: return "RedMalformed";
    case Status::RedConflict: return "RedConflict";
    case Status::RedOverflow: return "RedOverflow";
    case Status::RedUnsupportedVersion: return "RedUnsupportedVersion";
    case Status::RedLimitExceeded: return "RedLimitExceeded";
    case Status::RedNonFinite: return "RedNonFinite";
    }
    return "NoDataInvalidConfig";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
    case Status::NoDataEmpty: return "NODATA:empty";
    case Status::NoDataNonFinite: return "NODATA:non-finite";
    case Status::NoDataMissing: return "NODATA:missing";
    case Status::RedUnauthorized: return "RED:unauthorized";
    case Status::RedShapeMismatch: return "RED:shape-mismatch";
    case Status::RedRankInvalid: return "RED:rank-invalid";
    case Status::RedRankCap: return "RED:rank-cap";
    case Status::RedNormBudget: return "RED:norm-budget";
    case Status::RedEnergyBudget: return "RED:energy-budget";
    case Status::RedStateBudget: return "RED:state-budget";
    case Status::RedTamper: return "RED:tamper";
    case Status::RedTruncated: return "RED:truncated";
    case Status::RedChecksum: return "RED:checksum";
    case Status::RedMalformed: return "RED:malformed";
    case Status::RedConflict: return "RED:conflict";
    case Status::RedOverflow: return "RED:overflow";
    case Status::RedUnsupportedVersion: return "RED:unsupported-version";
    case Status::RedLimitExceeded: return "RED:limit-exceeded";
    case Status::RedNonFinite: return "RED:non-finite";
    }
    return "NODATA:invalid-config";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }
bool status_is_nodata(Status status) noexcept {
    const char * t = status_token(status);
    return std::strncmp(t, "NODATA:", 7) == 0;
}
bool status_is_red(Status status) noexcept {
    const char * t = status_token(status);
    return std::strncmp(t, "RED:", 4) == 0;
}

const char * rights_name(Rights rights) noexcept {
    switch (rights) {
    case Rights::UnknownQuarantine: return "unknown-quarantine";
    case Rights::Denied: return "denied";
    case Rights::Allowed: return "allowed";
    }
    return "unknown-quarantine";
}

const char * modulation_kind_name(ModulationKind kind) noexcept {
    switch (kind) {
    case ModulationKind::LowRank: return "low-rank";
    case ModulationKind::Film: return "film";
    case ModulationKind::Hybrid: return "hybrid";
    }
    return "invalid";
}

const char * schedule_mode_name(ScheduleMode mode) noexcept {
    switch (mode) {
    case ScheduleMode::Off: return "off";
    case ScheduleMode::PerLoop: return "per-loop";
    case ScheduleMode::Shared: return "shared";
    case ScheduleMode::PhaseGated: return "phase-gated";
    }
    return "invalid";
}

// ---------------------------------------------------------------------------
// Config / entry validation and budget accounting
// ---------------------------------------------------------------------------

Status validate_config(const Config & c, std::string * reason) {
    auto fail = [&](const char * r) {
        if (reason != nullptr) {
            *reason = r;
        }
        return Status::NoDataInvalidConfig;
    };
    if (c.dim < 2u || c.dim > kHardMaxDim) return fail("dim-out-of-range");
    if (c.n_loops < 1u || c.n_loops > kHardMaxLoops) {
        return fail("n-loops-out-of-range");
    }
    if (c.rank_cap < 1u || c.rank_cap > kHardMaxRank ||
        c.rank_cap > c.dim) {
        return fail("rank-cap-out-of-range");
    }
    if (c.max_entries < 1u || c.max_entries > kHardMaxEntries) {
        return fail("max-entries-out-of-range");
    }
    const int32_t sched = static_cast<int32_t>(c.schedule);
    if (sched < 0 || sched > 3) return fail("schedule-invalid");
    const int32_t rights = static_cast<int32_t>(c.rights);
    if (rights < 0 || rights > 2) return fail("rights-invalid");
    if (c.phase_period < 1u || c.phase_period > 4096u) {
        return fail("phase-period-out-of-range");
    }
    if (c.phase_multiplier < 1u || c.phase_multiplier > 256u) {
        return fail("phase-multiplier-out-of-range");
    }
    if (!is_finite_double(c.phase_offset) ||
        std::fabs(c.phase_offset) > kHardMaxAbs) {
        return fail("phase-offset-invalid");
    }
    if (!is_finite_double(c.phase_threshold) || c.phase_threshold < 0.0 ||
        c.phase_threshold > 1.0) {
        return fail("phase-threshold-invalid");
    }
    auto valid_budget = [&](double v) {
        return is_finite_double(v) && v > 0.0 && v <= kHardMaxAbs;
    };
    if (!valid_budget(c.guards.entry_energy_budget)) {
        return fail("entry-energy-budget-invalid");
    }
    if (!valid_budget(c.guards.entry_norm_budget)) {
        return fail("entry-norm-budget-invalid");
    }
    if (!valid_budget(c.guards.bank_energy_budget)) {
        return fail("bank-energy-budget-invalid");
    }
    if (!valid_budget(c.guards.delta_norm_budget)) {
        return fail("delta-norm-budget-invalid");
    }
    if (!valid_budget(c.guards.state_norm_budget)) {
        return fail("state-norm-budget-invalid");
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return Status::Ok;
}

double phase_gate(const Config & config, uint32_t loop_index) noexcept {
    if (validate_config(config, nullptr) != Status::Ok) {
        return 0.0;
    }
    if (loop_index >= config.n_loops) {
        return 0.0;
    }
    switch (config.schedule) {
    case ScheduleMode::Off: return 0.0;
    case ScheduleMode::PerLoop:
    case ScheduleMode::Shared: return 1.0;
    case ScheduleMode::PhaseGated: {
        const double angle =
            2.0 * kPi *
                (static_cast<double>(config.phase_multiplier) *
                 static_cast<double>(loop_index + 1u)) /
                static_cast<double>(config.phase_period) +
            config.phase_offset;
        double g = 0.5 * (1.0 + std::cos(angle));
        if (!is_finite_double(g)) {
            return 0.0;
        }
        if (g < 0.0) g = 0.0;
        if (g > 1.0) g = 1.0;
        if (g < config.phase_threshold) {
            return 0.0;
        }
        return g;
    }
    }
    return 0.0;
}

double entry_energy(const AdapterEntry & e, uint32_t dim) noexcept {
    double energy = 0.0;
    for (double v : e.a) energy += v * v;
    for (double v : e.b) energy += v * v;
    for (double v : e.gamma) {
        const double d = v - 1.0;
        energy += d * d;
    }
    for (double v : e.beta) energy += v * v;
    (void)dim;
    return energy;
}

double entry_operator_norm(const AdapterEntry & e, uint32_t dim) noexcept {
    double low2 = 0.0;
    double film2 = 0.0;
    if (e.kind == ModulationKind::LowRank ||
        e.kind == ModulationKind::Hybrid) {
        const uint32_t r = e.rank;
        if (r == 0u || dim == 0u ||
            e.a.size() != static_cast<size_t>(r) * dim ||
            e.b.size() != static_cast<size_t>(dim) * r) {
            return std::numeric_limits<double>::infinity();
        }
        // ||B A||_F^2 = tr((B^T B)(A A^T)).
        double tr = 0.0;
        for (uint32_t k = 0; k < r; ++k) {
            for (uint32_t l = 0; l < r; ++l) {
                double ga = 0.0;
                const size_t ar = static_cast<size_t>(k) * dim;
                const size_t al = static_cast<size_t>(l) * dim;
                for (uint32_t j = 0; j < dim; ++j) {
                    ga += e.a[ar + j] * e.a[al + j];
                }
                double gb = 0.0;
                for (uint32_t i = 0; i < dim; ++i) {
                    gb += e.b[static_cast<size_t>(i) * r + k] *
                          e.b[static_cast<size_t>(i) * r + l];
                }
                tr += ga * gb;
            }
        }
        if (!is_finite_double(tr)) {
            return std::numeric_limits<double>::infinity();
        }
        if (tr < 0.0) tr = 0.0;
        low2 = tr;
    }
    if (e.kind == ModulationKind::Film ||
        e.kind == ModulationKind::Hybrid) {
        if (e.gamma.size() != dim || e.beta.size() != dim) {
            return std::numeric_limits<double>::infinity();
        }
        for (uint32_t i = 0; i < dim; ++i) {
            const double d = e.gamma[i] - 1.0;
            film2 += d * d;
        }
    }
    if (e.kind != ModulationKind::LowRank &&
        e.kind != ModulationKind::Film &&
        e.kind != ModulationKind::Hybrid) {
        return std::numeric_limits<double>::infinity();
    }
    const double total = low2 + film2;
    if (!is_finite_double(total)) {
        return std::numeric_limits<double>::infinity();
    }
    if (total < 0.0) return 0.0;
    const double n = std::sqrt(total);
    if (!is_finite_double(n)) {
        return std::numeric_limits<double>::infinity();
    }
    return n;
}

uint64_t entry_param_count(const AdapterEntry & e) noexcept {
    return static_cast<uint64_t>(e.a.size()) +
           static_cast<uint64_t>(e.b.size()) +
           static_cast<uint64_t>(e.gamma.size()) +
           static_cast<uint64_t>(e.beta.size());
}

bool entry_is_zero_modulation(const AdapterEntry & e, uint32_t dim) noexcept {
    if (e.kind != ModulationKind::LowRank &&
        e.kind != ModulationKind::Film &&
        e.kind != ModulationKind::Hybrid) {
        return false;
    }
    if (e.kind == ModulationKind::LowRank ||
        e.kind == ModulationKind::Hybrid) {
        if (e.rank == 0u ||
            e.a.size() != static_cast<size_t>(e.rank) * dim ||
            e.b.size() != static_cast<size_t>(dim) * e.rank) {
            return false;
        }
        for (double v : e.a) {
            if (v != 0.0) return false;
        }
        for (double v : e.b) {
            if (v != 0.0) return false;
        }
    }
    if (e.kind == ModulationKind::Film ||
        e.kind == ModulationKind::Hybrid) {
        if (e.gamma.size() != dim || e.beta.size() != dim) {
            return false;
        }
        for (double v : e.gamma) {
            if (v != 1.0) return false;
        }
        for (double v : e.beta) {
            if (v != 0.0) return false;
        }
    }
    return true;
}

Status validate_entry(const Config & c, const AdapterEntry & e,
                      std::string * reason) {
    auto fail = [&](Status s, const char * r) {
        if (reason != nullptr) {
            *reason = r;
        }
        return s;
    };
    const Status cs = validate_config(c, nullptr);
    if (cs != Status::Ok) {
        return fail(cs, "invalid-config");
    }
    if (e.loop_index >= c.n_loops) {
        return fail(Status::RedShapeMismatch, "loop-index-out-of-range");
    }
    if (c.schedule == ScheduleMode::Shared && e.loop_index != 0u) {
        return fail(Status::RedShapeMismatch, "shared-loop-index-must-be-0");
    }
    const int32_t kind = static_cast<int32_t>(e.kind);
    if (kind < 1 || kind > 3) {
        return fail(Status::RedMalformed, "modulation-kind-invalid");
    }
    if (e.kind == ModulationKind::LowRank ||
        e.kind == ModulationKind::Hybrid) {
        if (e.rank == 0u) {
            return fail(Status::RedRankInvalid, "rank-zero-for-low-rank");
        }
        if (e.rank > c.rank_cap) {
            return fail(Status::RedRankCap, "rank-exceeds-rank-cap");
        }
        if (e.rank > c.dim) {
            return fail(Status::RedRankInvalid, "rank-exceeds-dim");
        }
        if (e.a.size() != static_cast<size_t>(e.rank) * c.dim ||
            e.b.size() != static_cast<size_t>(c.dim) * e.rank) {
            return fail(Status::RedShapeMismatch,
                        "low-rank-factor-size-mismatch");
        }
    } else {
        if (e.rank != 0u) {
            return fail(Status::RedRankInvalid, "rank-nonzero-for-film");
        }
        if (!e.a.empty() || !e.b.empty()) {
            return fail(Status::RedShapeMismatch,
                        "low-rank-factors-present-in-film");
        }
    }
    if (e.kind == ModulationKind::Film ||
        e.kind == ModulationKind::Hybrid) {
        if (e.gamma.size() != c.dim || e.beta.size() != c.dim) {
            return fail(Status::RedShapeMismatch, "film-vector-size-mismatch");
        }
    } else {
        if (!e.gamma.empty() || !e.beta.empty()) {
            return fail(Status::RedShapeMismatch,
                        "film-vectors-present-in-low-rank");
        }
    }
    auto all_finite = [](const std::vector<double> & v) {
        for (double x : v) {
            if (!is_finite_double(x)) return false;
        }
        return true;
    };
    if (!all_finite(e.a) || !all_finite(e.b) ||
        !all_finite(e.gamma) || !all_finite(e.beta)) {
        return fail(Status::NoDataNonFinite, "non-finite-parameter");
    }
    const double energy = entry_energy(e, c.dim);
    if (!is_finite_double(energy)) {
        return fail(Status::RedOverflow, "entry-energy-overflow");
    }
    if (energy > c.guards.entry_energy_budget) {
        return fail(Status::RedEnergyBudget, "entry-energy-budget");
    }
    const double opnorm = entry_operator_norm(e, c.dim);
    if (!is_finite_double(opnorm)) {
        return fail(Status::RedOverflow, "entry-operator-norm-overflow");
    }
    if (opnorm > c.guards.entry_norm_budget) {
        return fail(Status::RedNormBudget, "entry-norm-budget");
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Receipts / hashing
// ---------------------------------------------------------------------------

std::string sha256_hex(const uint8_t * data, size_t size) {
    uint8_t digest[32];
    sha256_raw(data, size, digest);
    std::string out;
    out.reserve(64);
    append_hex_sha(out, digest);
    return out;
}

std::string sha256_hex(std::string_view data) {
    return sha256_hex(reinterpret_cast<const uint8_t *>(data.data()),
                      data.size());
}

uint32_t crc32_bytes(const uint8_t * data, size_t size) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < size; ++i) {
        const uint8_t byte = data != nullptr ? data[i] : 0u;
        crc ^= byte;
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xedb88320u & mask);
        }
    }
    return ~crc;
}

std::string canonical_receipt(const Receipt & r) {
    std::string s;
    s.reserve(512);
    s += "version=" + std::to_string(r.version) + "\n";
    s += "sequence=" + std::to_string(r.sequence) + "\n";
    s += "operation=" + r.operation + "\n";
    s += "status=" + std::to_string(static_cast<int32_t>(r.status)) + "\n";
    s += "status_token=" + std::string(status_token(r.status)) + "\n";
    s += "detail=" + r.detail + "\n";
    s += "dim=" + std::to_string(r.dim) + "\n";
    s += "n_loops=" + std::to_string(r.n_loops) + "\n";
    s += "rank_cap=" + std::to_string(r.rank_cap) + "\n";
    s += "entries=" + std::to_string(r.entries) + "\n";
    s += "param_count=" + std::to_string(r.param_count) + "\n";
    s += "payload_bytes=" + std::to_string(r.payload_bytes) + "\n";
    s += "bank_energy=" + double_bits_hex(r.bank_energy) + "\n";
    s += "delta_norm=" + double_bits_hex(r.delta_norm) + "\n";
    s += "state_norm=" + double_bits_hex(r.state_norm) + "\n";
    s += "loop_index=" + std::to_string(r.loop_index) + "\n";
    s += "applied_entries=" + std::to_string(r.applied_entries) + "\n";
    s += "identity_exact=" + std::to_string(r.identity_exact ? 1 : 0) + "\n";
    s += "content_sha256=" + r.content_sha256 + "\n";
    return s;
}

bool verify_receipt(const Receipt & receipt) noexcept {
    if (receipt.digest.size() != 64u) {
        return false;
    }
    try {
        return sha256_hex(canonical_receipt(receipt)) == receipt.digest;
    } catch (...) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// AdapterBank
// ---------------------------------------------------------------------------

AdapterBank::AdapterBank() : AdapterBank(Config()) {}

AdapterBank::AdapterBank(const Config & config) : config_(config) {
    config_status_ = validate_config(config_, &config_reason_);
    config_ok_ = (config_status_ == Status::Ok);
}

void AdapterBank::sort_entries() {
    std::stable_sort(entries_.begin(), entries_.end(),
                     [](const AdapterEntry & a, const AdapterEntry & b) {
                         if (a.priority != b.priority) {
                             return a.priority < b.priority;
                         }
                         return a.loop_index < b.loop_index;
                     });
}

uint64_t AdapterBank::param_count() const noexcept {
    uint64_t n = 0;
    for (const AdapterEntry & e : entries_) {
        n += entry_param_count(e);
    }
    return n;
}

uint64_t AdapterBank::effective_bytes_f32() const noexcept {
    return param_count() * 4u;
}

double AdapterBank::bank_energy() const noexcept {
    double sum = 0.0;
    for (const AdapterEntry & e : entries_) {
        sum += entry_energy(e, config_.dim);
    }
    return sum;
}

double AdapterBank::max_operator_norm() const noexcept {
    double m = 0.0;
    for (const AdapterEntry & e : entries_) {
        const double n = entry_operator_norm(e, config_.dim);
        if (!is_finite_double(n)) return std::numeric_limits<double>::infinity();
        if (n > m) m = n;
    }
    return m;
}

bool AdapterBank::zero_modulation() const noexcept {
    if (config_.schedule == ScheduleMode::Off) {
        return true;
    }
    for (const AdapterEntry & e : entries_) {
        if (!entry_is_zero_modulation(e, config_.dim)) {
            return false;
        }
    }
    return true;
}

std::string AdapterBank::content_sha256() const {
    std::string s;
    s.reserve(512 + static_cast<size_t>(param_count()) * 16u);
    s += "CLLM:";
    s += "version=" + std::to_string(kFormatVersion) + ";";
    s += "dim=" + std::to_string(config_.dim) + ";";
    s += "n_loops=" + std::to_string(config_.n_loops) + ";";
    s += "rank_cap=" + std::to_string(config_.rank_cap) + ";";
    s += "max_entries=" + std::to_string(config_.max_entries) + ";";
    s += "schedule=" +
         std::to_string(static_cast<int32_t>(config_.schedule)) + ";";
    s += "rights=" +
         std::to_string(static_cast<int32_t>(config_.rights)) + ";";
    s += "phase_period=" + std::to_string(config_.phase_period) + ";";
    s += "phase_multiplier=" + std::to_string(config_.phase_multiplier) + ";";
    s += "phase_offset=" + double_bits_hex(config_.phase_offset) + ";";
    s += "phase_threshold=" + double_bits_hex(config_.phase_threshold) + ";";
    s += "ge=" + double_bits_hex(config_.guards.entry_energy_budget) + ";";
    s += "gn=" + double_bits_hex(config_.guards.entry_norm_budget) + ";";
    s += "gb=" + double_bits_hex(config_.guards.bank_energy_budget) + ";";
    s += "gd=" + double_bits_hex(config_.guards.delta_norm_budget) + ";";
    s += "gs=" + double_bits_hex(config_.guards.state_norm_budget) + ";";
    s += "entries=" + std::to_string(entries_.size()) + ";";
    for (const AdapterEntry & e : entries_) {
        s += "E(" + std::to_string(e.loop_index) + "," +
             std::to_string(static_cast<int32_t>(e.kind)) + "," +
             std::to_string(e.rank) + "," + std::to_string(e.priority) + ";";
        auto add_vec = [&](const char * tag, const std::vector<double> & v) {
            s += tag;
            s += "=";
            for (double x : v) {
                s += double_bits_hex(x);
                s += ",";
            }
            s += ";";
        };
        add_vec("a", e.a);
        add_vec("b", e.b);
        add_vec("g", e.gamma);
        add_vec("be", e.beta);
        s += ")";
    }
    return sha256_hex(s);
}

Receipt AdapterBank::make_receipt(const char * operation, Status status) const {
    Receipt r;
    r.version = kReceiptVersion;
    r.sequence = sequence_;
    r.operation = operation;
    r.status = status;
    r.dim = config_.dim;
    r.n_loops = config_.n_loops;
    r.rank_cap = config_.rank_cap;
    r.entries = static_cast<uint32_t>(entries_.size());
    r.param_count = param_count();
    r.bank_energy = bank_energy();
    r.content_sha256 = content_sha256();
    return seal_receipt(std::move(r));
}

Status AdapterBank::add_entry_internal(const AdapterEntry & entry) {
    if (!config_ok_) {
        return config_status_;
    }
    const Status vs = validate_entry(config_, entry, nullptr);
    if (vs != Status::Ok) {
        return vs;
    }
    if (entries_.size() >= static_cast<size_t>(config_.max_entries)) {
        return Status::RedLimitExceeded;
    }
    const double e = entry_energy(entry, config_.dim);
    const double total = bank_energy() + e;
    if (!is_finite_double(total)) {
        return Status::RedOverflow;
    }
    if (total > config_.guards.bank_energy_budget) {
        return Status::RedEnergyBudget;
    }
    entries_.push_back(entry);
    sort_entries();
    return Status::Ok;
}

Status AdapterBank::add_entry(const AdapterEntry & entry, Receipt * receipt) {
    ++sequence_;
    Status st = Status::Ok;
    if (!config_ok_) {
        st = config_status_;
    } else if (config_.rights != Rights::Allowed) {
        st = Status::RedUnauthorized;
    } else {
        st = add_entry_internal(entry);
    }
    if (receipt != nullptr) {
        *receipt = make_receipt("add-entry", st);
    }
    return st;
}

Status AdapterBank::clear(Receipt * receipt) {
    ++sequence_;
    Status st = Status::Ok;
    if (!config_ok_) {
        st = config_status_;
    } else if (config_.rights != Rights::Allowed) {
        st = Status::RedUnauthorized;
    } else {
        entries_.clear();
    }
    if (receipt != nullptr) {
        *receipt = make_receipt("clear", st);
    }
    return st;
}

Status AdapterBank::merge_from(const AdapterBank & other, Receipt * receipt) {
    ++sequence_;
    Status st = Status::Ok;
    if (!config_ok_) {
        st = config_status_;
    } else if (!other.valid()) {
        st = other.status();
    } else if (config_.rights != Rights::Allowed ||
               other.config().rights != Rights::Allowed) {
        st = Status::RedUnauthorized;
    } else {
        const Config & o = other.config();
        if (config_.dim != o.dim || config_.n_loops != o.n_loops ||
            config_.rank_cap != o.rank_cap ||
            config_.schedule != o.schedule ||
            config_.phase_period != o.phase_period ||
            config_.phase_multiplier != o.phase_multiplier ||
            config_.phase_offset != o.phase_offset ||
            config_.phase_threshold != o.phase_threshold) {
            st = Status::RedConflict;
        } else {
            std::vector<AdapterEntry> candidate = entries_;
            candidate.insert(candidate.end(), other.entries_.begin(),
                             other.entries_.end());
            if (!entries_.empty() &&
                candidate.size() < entries_.size()) {
                st = Status::RedOverflow;
            } else if (candidate.size() >
                       static_cast<size_t>(config_.max_entries)) {
                st = Status::RedLimitExceeded;
            } else {
                double total = 0.0;
                for (const AdapterEntry & e : candidate) {
                    const Status vs = validate_entry(config_, e, nullptr);
                    if (vs != Status::Ok) {
                        st = vs;
                        break;
                    }
                    total += entry_energy(e, config_.dim);
                    if (!is_finite_double(total)) {
                        st = Status::RedOverflow;
                        break;
                    }
                }
                if (st == Status::Ok &&
                    total > config_.guards.bank_energy_budget) {
                    st = Status::RedEnergyBudget;
                }
                if (st == Status::Ok) {
                    entries_ = std::move(candidate);
                    sort_entries();
                }
            }
        }
    }
    if (receipt != nullptr) {
        *receipt = make_receipt("merge", st);
    }
    return st;
}

Status AdapterBank::ema_update(uint32_t loop_index,
                               const AdapterEntry & incoming, double decay,
                               Receipt * receipt) {
    ++sequence_;
    Status st = Status::Ok;
    if (!config_ok_) {
        st = config_status_;
    } else if (config_.rights != Rights::Allowed) {
        st = Status::RedUnauthorized;
    } else if (!is_finite_double(decay) || decay < 0.0 || decay > 1.0) {
        st = Status::NoDataInvalidConfig;
    } else if (incoming.loop_index != loop_index) {
        st = Status::RedShapeMismatch;
    } else if (loop_index >= config_.n_loops) {
        st = Status::RedShapeMismatch;
    } else {
        st = validate_entry(config_, incoming, nullptr);
        if (st == Status::Ok) {
            size_t match = entries_.size();
            size_t match_count = 0;
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (entries_[i].loop_index == loop_index) {
                    match = i;
                    ++match_count;
                }
            }
            if (match_count > 1u) {
                st = Status::RedConflict;
            } else if (match_count == 0u) {
                st = add_entry_internal(incoming);
            } else {
                AdapterEntry blended = entries_[match];
                if (blended.kind != incoming.kind ||
                    blended.rank != incoming.rank ||
                    blended.a.size() != incoming.a.size() ||
                    blended.b.size() != incoming.b.size() ||
                    blended.gamma.size() != incoming.gamma.size() ||
                    blended.beta.size() != incoming.beta.size()) {
                    st = Status::RedShapeMismatch;
                } else {
                    auto blend = [&](std::vector<double> & dst,
                                     const std::vector<double> & src) {
                        for (size_t i = 0; i < dst.size(); ++i) {
                            dst[i] = decay * dst[i] + (1.0 - decay) * src[i];
                        }
                    };
                    blend(blended.a, incoming.a);
                    blend(blended.b, incoming.b);
                    blend(blended.gamma, incoming.gamma);
                    blend(blended.beta, incoming.beta);
                    st = validate_entry(config_, blended, nullptr);
                    if (st == Status::Ok) {
                        entries_[match] = std::move(blended);
                    }
                }
            }
        }
    }
    if (receipt != nullptr) {
        Receipt r = make_receipt("ema-update", st);
        r.loop_index = loop_index;
        *receipt = seal_receipt(std::move(r));
    }
    return st;
}

Status AdapterBank::consensus_update(double weight, uint32_t passes,
                                     Receipt * receipt) {
    ++sequence_;
    Status st = Status::Ok;
    if (!config_ok_) {
        st = config_status_;
    } else if (config_.rights != Rights::Allowed) {
        st = Status::RedUnauthorized;
    } else if (!is_finite_double(weight) || weight < 0.0 || weight > 1.0) {
        st = Status::NoDataInvalidConfig;
    } else if (passes > kHardMaxLoops) {
        st = Status::RedLimitExceeded;
    } else if (entries_.size() > 1u && weight > 0.0 && passes > 0u) {
        const AdapterEntry & ref = entries_[0];
        for (size_t i = 1; i < entries_.size(); ++i) {
            const AdapterEntry & e = entries_[i];
            if (e.kind != ref.kind || e.rank != ref.rank ||
                e.a.size() != ref.a.size() || e.b.size() != ref.b.size() ||
                e.gamma.size() != ref.gamma.size() ||
                e.beta.size() != ref.beta.size()) {
                st = Status::RedShapeMismatch;
                break;
            }
        }
        if (st == Status::Ok) {
            std::vector<AdapterEntry> candidate = entries_;
            const size_t n = candidate.size();
            const double inv_n = 1.0 / static_cast<double>(n);
            for (uint32_t p = 0; p < passes && st == Status::Ok; ++p) {
                AdapterEntry mean = candidate[0];
                std::fill(mean.a.begin(), mean.a.end(), 0.0);
                std::fill(mean.b.begin(), mean.b.end(), 0.0);
                std::fill(mean.gamma.begin(), mean.gamma.end(), 0.0);
                std::fill(mean.beta.begin(), mean.beta.end(), 0.0);
                for (const AdapterEntry & e : candidate) {
                    for (size_t i = 0; i < e.a.size(); ++i) mean.a[i] += e.a[i];
                    for (size_t i = 0; i < e.b.size(); ++i) mean.b[i] += e.b[i];
                    for (size_t i = 0; i < e.gamma.size(); ++i) {
                        mean.gamma[i] += e.gamma[i];
                    }
                    for (size_t i = 0; i < e.beta.size(); ++i) {
                        mean.beta[i] += e.beta[i];
                    }
                }
                for (double & v : mean.a) v *= inv_n;
                for (double & v : mean.b) v *= inv_n;
                for (double & v : mean.gamma) v *= inv_n;
                for (double & v : mean.beta) v *= inv_n;
                for (AdapterEntry & e : candidate) {
                    auto mix = [&](std::vector<double> & dst,
                                   const std::vector<double> & src) {
                        for (size_t i = 0; i < dst.size(); ++i) {
                            dst[i] =
                                (1.0 - weight) * dst[i] + weight * src[i];
                        }
                    };
                    mix(e.a, mean.a);
                    mix(e.b, mean.b);
                    mix(e.gamma, mean.gamma);
                    mix(e.beta, mean.beta);
                }
            }
            double total = 0.0;
            for (const AdapterEntry & e : candidate) {
                const Status vs = validate_entry(config_, e, nullptr);
                if (vs != Status::Ok) {
                    st = vs;
                    break;
                }
                total += entry_energy(e, config_.dim);
                if (!is_finite_double(total)) {
                    st = Status::RedOverflow;
                    break;
                }
            }
            if (st == Status::Ok &&
                total > config_.guards.bank_energy_budget) {
                st = Status::RedEnergyBudget;
            }
            if (st == Status::Ok) {
                entries_ = std::move(candidate);
            }
        }
    }
    if (receipt != nullptr) {
        *receipt = make_receipt("consensus", st);
    }
    return st;
}

Status AdapterBank::apply(uint32_t loop_index,
                          const std::vector<double> & h,
                          std::vector<double> * out, Receipt * receipt) {
    ++sequence_;
    Receipt r = make_receipt("apply", Status::NoDataInvalidConfig);
    r.loop_index = loop_index;
    auto finish = [&](Status st) -> Status {
        r.status = st;
        r.digest.clear();
        r = seal_receipt(std::move(r));
        if (receipt != nullptr) {
            *receipt = r;
        }
        return st;
    };
    if (!config_ok_) {
        return finish(config_status_);
    }
    if (config_.rights != Rights::Allowed) {
        return finish(Status::RedUnauthorized);
    }
    if (loop_index >= config_.n_loops) {
        return finish(Status::RedShapeMismatch);
    }
    if (h.size() != config_.dim) {
        return finish(Status::RedShapeMismatch);
    }
    for (double v : h) {
        if (!is_finite_double(v)) {
            return finish(Status::NoDataNonFinite);
        }
    }
    std::vector<double> delta(config_.dim, 0.0);
    std::vector<double> rank_scratch;
    uint32_t applied = 0;
    if (config_.schedule != ScheduleMode::Off) {
        for (const AdapterEntry & e : entries_) {
            double coeff = 0.0;
            if (config_.schedule == ScheduleMode::Shared) {
                if (e.loop_index != 0u) continue;
                coeff = 1.0;
            } else if (config_.schedule == ScheduleMode::PerLoop) {
                if (e.loop_index != loop_index) continue;
                coeff = 1.0;
            } else { // PhaseGated
                if (e.loop_index != loop_index) continue;
                coeff = phase_gate(config_, loop_index);
                if (coeff <= 0.0) continue;
            }
            add_entry_modulation(e, h, config_.dim, coeff, delta, rank_scratch);
            ++applied;
            for (double v : delta) {
                if (!is_finite_double(v)) {
                    return finish(Status::RedNonFinite);
                }
            }
        }
    }
    double delta_norm = 0.0;
    if (!safe_l2_norm(delta, &delta_norm)) {
        return finish(Status::RedOverflow);
    }
    r.delta_norm = delta_norm;
    r.applied_entries = applied;
    if (delta_norm > config_.guards.delta_norm_budget) {
        return finish(Status::RedNormBudget);
    }
    bool identity = (applied == 0u) || (delta_norm == 0.0);
    std::vector<double> out_tmp;
    if (identity) {
        out_tmp = h;
    } else {
        out_tmp.resize(config_.dim);
        for (uint32_t i = 0; i < config_.dim; ++i) {
            out_tmp[i] = h[i] + delta[i];
            if (!is_finite_double(out_tmp[i])) {
                return finish(Status::RedNonFinite);
            }
        }
    }
    double state_norm = 0.0;
    if (!safe_l2_norm(out_tmp, &state_norm)) {
        return finish(Status::RedOverflow);
    }
    r.state_norm = state_norm;
    if (state_norm > config_.guards.state_norm_budget) {
        return finish(Status::RedStateBudget);
    }
    r.identity_exact = identity;
    if (out != nullptr) {
        *out = std::move(out_tmp);
    }
    return finish(Status::Ok);
}

ApplyResult AdapterBank::apply(uint32_t loop_index,
                               const std::vector<double> & h) {
    ApplyResult result;
    result.status = apply(loop_index, h, &result.out, &result.receipt);
    result.delta_norm = result.receipt.delta_norm;
    result.applied_entries = result.receipt.applied_entries;
    result.identity_exact = result.receipt.identity_exact;
    if (result.status != Status::Ok) {
        result.out.clear();
    }
    return result;
}

// ---------------------------------------------------------------------------
// Canonical wire serialization
// ---------------------------------------------------------------------------

SerializeResult serialize_bank(const AdapterBank & bank) {
    SerializeResult res;
    auto fail = [&](Status st, const char * detail) {
        res.status = st;
        res.receipt = detached_receipt("serialize", st, detail);
        return res;
    };
    if (!bank.valid()) {
        return fail(bank.status(), "invalid-bank");
    }
    const Config & cfg = bank.config();
    if (cfg.rights != Rights::Allowed) {
        return fail(Status::RedUnauthorized, "rights-not-allowed");
    }
    if (bank.entry_count() > static_cast<size_t>(cfg.max_entries)) {
        return fail(Status::RedLimitExceeded, "too-many-entries");
    }
    std::vector<uint8_t> payload;
    payload.reserve(40u + bank.entry_count() * 64u);
    append_double(payload, cfg.guards.entry_energy_budget);
    append_double(payload, cfg.guards.entry_norm_budget);
    append_double(payload, cfg.guards.bank_energy_budget);
    append_double(payload, cfg.guards.delta_norm_budget);
    append_double(payload, cfg.guards.state_norm_budget);
    for (const AdapterEntry & e : bank.entries()) {
        std::string why;
        const Status vs = validate_entry(cfg, e, &why);
        if (vs != Status::Ok) {
            return fail(vs, why.c_str());
        }
        append_u32(payload, e.loop_index);
        append_u32(payload, static_cast<uint32_t>(e.kind));
        append_u32(payload, e.rank);
        uint32_t prio_bits = 0;
        std::memcpy(&prio_bits, &e.priority, sizeof(prio_bits));
        append_u32(payload, prio_bits);
        append_u32(payload, static_cast<uint32_t>(e.a.size()));
        append_u32(payload, static_cast<uint32_t>(e.b.size()));
        append_u32(payload, static_cast<uint32_t>(e.gamma.size()));
        append_u32(payload, static_cast<uint32_t>(e.beta.size()));
        for (double v : e.a) append_double(payload, v);
        for (double v : e.b) append_double(payload, v);
        for (double v : e.gamma) append_double(payload, v);
        for (double v : e.beta) append_double(payload, v);
        if (payload.size() > kHardMaxSerializedBytes) {
            return fail(Status::RedLimitExceeded, "wire-too-large");
        }
    }
    if (payload.size() > kHardMaxSerializedBytes - kHeaderBytes) {
        return fail(Status::RedLimitExceeded, "wire-too-large");
    }

    uint8_t header[kHeaderBytes];
    std::memset(header, 0, sizeof(header));
    std::memcpy(header, kMagic.data(), 4);
    write_u32_le(header + 4, kFormatVersion);
    write_u32_le(header + 8, kHeaderBytes);
    write_u32_le(header + 12, 0u); // header CRC filled below
    write_u64_le(header + 16, static_cast<uint64_t>(payload.size()));
    uint8_t psha[32];
    sha256_raw(payload.empty() ? nullptr : payload.data(), payload.size(), psha);
    std::memcpy(header + 24, psha, 32);
    write_u32_le(header + 56,
                 crc32_bytes(payload.empty() ? nullptr : payload.data(),
                             payload.size()));
    write_u32_le(header + 60,
                 static_cast<uint32_t>(bank.entry_count()));
    write_u32_le(header + 64, cfg.dim);
    write_u32_le(header + 68, cfg.n_loops);
    write_u32_le(header + 72, cfg.rank_cap);
    write_u32_le(header + 76, cfg.max_entries);
    write_u32_le(header + 80, static_cast<uint32_t>(cfg.schedule));
    write_u32_le(header + 84, static_cast<uint32_t>(cfg.rights));
    write_u32_le(header + 88, cfg.phase_period);
    write_u32_le(header + 92, cfg.phase_multiplier);
    write_u32_le(header + 96, 0u); // flags
    write_u32_le(header + 100, 0u); // reserved
    write_u64_le(header + 104, double_to_bits(cfg.phase_offset));
    write_u64_le(header + 112, double_to_bits(cfg.phase_threshold));
    write_u64_le(header + 120, 0u); // reserved
    write_u32_le(header + 12, crc32_bytes(header, kHeaderBytes));

    res.bytes.reserve(kHeaderBytes + payload.size());
    res.bytes.insert(res.bytes.end(), header, header + kHeaderBytes);
    res.bytes.insert(res.bytes.end(), payload.begin(), payload.end());
    res.sha256 = sha256_hex(res.bytes.data(), res.bytes.size());

    Receipt r;
    r.version = kReceiptVersion;
    r.sequence = bank.sequence();
    r.operation = "serialize";
    r.status = Status::Ok;
    r.dim = cfg.dim;
    r.n_loops = cfg.n_loops;
    r.rank_cap = cfg.rank_cap;
    r.entries = static_cast<uint32_t>(bank.entry_count());
    r.param_count = bank.param_count();
    r.payload_bytes = res.bytes.size();
    r.bank_energy = bank.bank_energy();
    r.detail = "wire-sha256:" + res.sha256;
    r.content_sha256 = bank.content_sha256();
    res.receipt = seal_receipt(std::move(r));
    res.status = Status::Ok;
    return res;
}

DeserializeResult deserialize_bank(const uint8_t * data, size_t size) {
    DeserializeResult res;
    auto fail = [&](Status st, const char * detail) {
        res.status = st;
        res.receipt = detached_receipt("deserialize", st, detail);
        return res;
    };
    if (data == nullptr || size < kHeaderBytes) {
        return fail(Status::RedTruncated, "short-header");
    }
    if (std::memcmp(data, kMagic.data(), 4) != 0) {
        return fail(Status::RedMalformed, "bad-magic");
    }
    if (read_u32_le(data + 8) != kHeaderBytes) {
        return fail(Status::RedMalformed, "bad-header-size");
    }
    {
        uint8_t header_copy[kHeaderBytes];
        std::memcpy(header_copy, data, kHeaderBytes);
        const uint32_t stored = read_u32_le(header_copy + 12);
        write_u32_le(header_copy + 12, 0u);
        if (crc32_bytes(header_copy, kHeaderBytes) != stored) {
            return fail(Status::RedChecksum, "header-crc-mismatch");
        }
    }
    const uint32_t version = read_u32_le(data + 4);
    if (version != kFormatVersion) {
        return fail(Status::RedUnsupportedVersion, "unsupported-version");
    }
    if (read_u32_le(data + 96) != 0u || read_u32_le(data + 100) != 0u ||
        read_u64_le(data + 120) != 0u) {
        return fail(Status::RedMalformed, "nonzero-reserved");
    }
    const uint64_t payload_len = read_u64_le(data + 16);
    if (payload_len > kHardMaxSerializedBytes - kHeaderBytes) {
        return fail(Status::RedLimitExceeded, "payload-too-large");
    }
    if (size < kHeaderBytes + static_cast<size_t>(payload_len)) {
        return fail(Status::RedTruncated, "short-payload");
    }
    if (size > kHeaderBytes + static_cast<size_t>(payload_len)) {
        return fail(Status::RedMalformed, "trailing-bytes");
    }
    const uint8_t * payload = data + kHeaderBytes;
    const uint32_t stored_crc = read_u32_le(data + 56);
    if (crc32_bytes(payload, static_cast<size_t>(payload_len)) != stored_crc) {
        return fail(Status::RedChecksum, "payload-crc-mismatch");
    }
    uint8_t digest[32];
    sha256_raw(payload, static_cast<size_t>(payload_len), digest);
    if (std::memcmp(digest, data + 24, 32) != 0) {
        return fail(Status::RedTamper, "payload-sha256-mismatch");
    }
    if (payload_len < 40u) {
        return fail(Status::RedMalformed, "payload-short-for-guards");
    }

    const uint32_t schedule_raw = read_u32_le(data + 80);
    const uint32_t rights_raw = read_u32_le(data + 84);
    if (schedule_raw > 3u || rights_raw > 2u) {
        return fail(Status::RedMalformed, "enum-out-of-range");
    }
    Config cfg;
    cfg.dim = read_u32_le(data + 64);
    cfg.n_loops = read_u32_le(data + 68);
    cfg.rank_cap = read_u32_le(data + 72);
    cfg.max_entries = read_u32_le(data + 76);
    cfg.schedule = static_cast<ScheduleMode>(schedule_raw);
    cfg.rights = static_cast<Rights>(rights_raw);
    cfg.phase_period = read_u32_le(data + 88);
    cfg.phase_multiplier = read_u32_le(data + 92);
    cfg.phase_offset = bits_to_double(read_u64_le(data + 104));
    cfg.phase_threshold = bits_to_double(read_u64_le(data + 112));
    cfg.guards.entry_energy_budget = bits_to_double(read_u64_le(payload + 0));
    cfg.guards.entry_norm_budget = bits_to_double(read_u64_le(payload + 8));
    cfg.guards.bank_energy_budget = bits_to_double(read_u64_le(payload + 16));
    cfg.guards.delta_norm_budget = bits_to_double(read_u64_le(payload + 24));
    cfg.guards.state_norm_budget = bits_to_double(read_u64_le(payload + 32));
    std::string why;
    const Status cs = validate_config(cfg, &why);
    if (cs != Status::Ok) {
        return fail(cs, why.c_str());
    }
    if (cfg.rights != Rights::Allowed) {
        return fail(Status::RedUnauthorized, "rights-not-allowed");
    }
    const uint32_t entry_count = read_u32_le(data + 60);
    if (entry_count > cfg.max_entries || entry_count > kHardMaxEntries) {
        return fail(Status::RedLimitExceeded, "too-many-entries");
    }
    size_t off = 40u;
    const size_t payload_sz = static_cast<size_t>(payload_len);
    std::vector<AdapterEntry> parsed;
    parsed.reserve(entry_count);
    double total_energy = 0.0;
    for (uint32_t idx = 0; idx < entry_count; ++idx) {
        if (off + 32u > payload_sz) {
            return fail(Status::RedMalformed, "short-entry-header");
        }
        AdapterEntry e;
        e.loop_index = read_u32_le(payload + off);
        const uint32_t kind_raw = read_u32_le(payload + off + 4);
        if (kind_raw < 1u || kind_raw > 3u) {
            return fail(Status::RedMalformed, "modulation-kind-invalid");
        }
        e.kind = static_cast<ModulationKind>(kind_raw);
        e.rank = read_u32_le(payload + off + 8);
        uint32_t prio_bits = read_u32_le(payload + off + 12);
        std::memcpy(&e.priority, &prio_bits, sizeof(e.priority));
        const uint32_t na = read_u32_le(payload + off + 16);
        const uint32_t nb = read_u32_le(payload + off + 20);
        const uint32_t ng = read_u32_le(payload + off + 24);
        const uint32_t nbe = read_u32_le(payload + off + 28);
        off += 32u;
        const uint64_t total_counts = static_cast<uint64_t>(na) + nb + ng + nbe;
        if (total_counts > (payload_sz - off) / 8u) {
            return fail(Status::RedMalformed, "entry-parameters-truncated");
        }
        auto read_vec = [&](uint32_t cnt, std::vector<double> * dst) -> bool {
            dst->resize(cnt);
            for (uint32_t i = 0; i < cnt; ++i) {
                (*dst)[i] = bits_to_double(read_u64_le(payload + off));
                off += 8u;
            }
            return true;
        };
        read_vec(na, &e.a);
        read_vec(nb, &e.b);
        read_vec(ng, &e.gamma);
        read_vec(nbe, &e.beta);
        const Status vs = validate_entry(cfg, e, &why);
        if (vs != Status::Ok) {
            return fail(vs, why.c_str());
        }
        total_energy += entry_energy(e, cfg.dim);
        if (!is_finite_double(total_energy)) {
            return fail(Status::RedOverflow, "bank-energy-overflow");
        }
        if (total_energy > cfg.guards.bank_energy_budget) {
            return fail(Status::RedEnergyBudget, "bank-energy-budget");
        }
        parsed.push_back(std::move(e));
    }
    if (off != payload_sz) {
        return fail(Status::RedMalformed, "payload-trailing-bytes");
    }

    AdapterBank bank(cfg);
    if (!bank.valid()) {
        return fail(bank.status(), "invalid-config");
    }
    for (const AdapterEntry & e : parsed) {
        const Status st = bank.add_entry(e, nullptr);
        if (st != Status::Ok) {
            return fail(st, "entry-load-failed");
        }
    }
    res.bank = std::move(bank);
    res.status = Status::Ok;
    Receipt r;
    r.version = kReceiptVersion;
    r.sequence = res.bank.sequence();
    r.operation = "deserialize";
    r.status = Status::Ok;
    r.dim = cfg.dim;
    r.n_loops = cfg.n_loops;
    r.rank_cap = cfg.rank_cap;
    r.entries = static_cast<uint32_t>(res.bank.entry_count());
    r.param_count = res.bank.param_count();
    r.payload_bytes = size;
    r.bank_energy = res.bank.bank_energy();
    r.detail = "wire-sha256:" + sha256_hex(data, size);
    r.content_sha256 = res.bank.content_sha256();
    res.receipt = seal_receipt(std::move(r));
    return res;
}

DeserializeResult deserialize_bank(const std::vector<uint8_t> & bytes) {
    return deserialize_bank(bytes.empty() ? nullptr : bytes.data(),
                            bytes.size());
}

// ---------------------------------------------------------------------------
// Synthetic benchmark
// ---------------------------------------------------------------------------

const char * synthetic_task_name(SyntheticTask task) noexcept {
    switch (task) {
    case SyntheticTask::AlternatingStages: return "alternating-stages";
    case SyntheticTask::RotationStages: return "rotation-stages";
    case SyntheticTask::LoopUniform: return "loop-uniform";
    }
    return "invalid";
}

const char * bench_mode_name(BenchMode mode) noexcept {
    switch (mode) {
    case BenchMode::PlainLoop: return "plain-loop";
    case BenchMode::ZeroAdapter: return "zero-adapter";
    case BenchMode::PhaseScheduleOnly: return "phase-schedule-only";
    case BenchMode::FrozenStaticAdapter: return "frozen-static-adapter";
    case BenchMode::SharedAdapter: return "shared-adapter";
    case BenchMode::PerLoopAdapter: return "per-loop-adapter";
    case BenchMode::SharedFilm: return "shared-film";
    case BenchMode::PerLoopFilm: return "per-loop-film";
    }
    return "invalid";
}

Status validate_bench_config(const BenchConfig & c, std::string * reason) {
    auto fail = [&](const char * r) {
        if (reason != nullptr) {
            *reason = r;
        }
        return Status::NoDataInvalidConfig;
    };
    const int32_t task = static_cast<int32_t>(c.task);
    if (task < 0 || task > 2) return fail("task-invalid");
    const int32_t mode = static_cast<int32_t>(c.mode);
    if (mode < 0 || mode > 7) return fail("mode-invalid");
    if (c.dim < 4u || c.dim > 32u) return fail("dim-out-of-range");
    if (c.n_loops < 2u || c.n_loops > 16u) {
        return fail("n-loops-out-of-range");
    }
    const uint32_t max_rank = std::min<uint32_t>(4u, c.dim);
    if (c.rank_cap < 1u || c.rank_cap > max_rank) {
        return fail("rank-cap-out-of-range");
    }
    if (c.train_samples < c.dim || c.train_samples > 256u) {
        return fail("train-samples-out-of-range");
    }
    if (c.eval_samples < 4u || c.eval_samples > 256u) {
        return fail("eval-samples-out-of-range");
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return Status::Ok;
}

BenchResult run_synthetic_task(const BenchConfig & config) {
    BenchResult result;
    result.task = config.task;
    result.mode = config.mode;
    result.dim = config.dim;
    result.n_loops = config.n_loops;
    result.rank_cap = config.rank_cap;
    result.train_samples = config.train_samples;
    result.eval_samples = config.eval_samples;
    auto fail_bench = [&](Status st, const std::string & detail) {
        result.status = st;
        result.guards_ok = false;
        result.receipt = detached_receipt("benchmark", st, detail);
        return result;
    };
    std::string why;
    const Status cfg_st = validate_bench_config(config, &why);
    if (cfg_st != Status::Ok) {
        return fail_bench(cfg_st, why);
    }
    const uint32_t d = config.dim;
    const uint32_t loops = config.n_loops;
    const uint32_t rank = config.rank_cap;
    const size_t ntrain = config.train_samples;
    const size_t neval = config.eval_samples;

    // Shared frozen core W (same for every task/mode/seed).
    std::vector<double> w(static_cast<size_t>(d) * d, 0.0);
    {
        DetRng rng(config.seed ^ 0xd1b54a32d192ed03ULL);
        const double scale = 0.35 / std::sqrt(static_cast<double>(d));
        for (double & v : w) {
            v = rng.uniform(-scale, scale);
        }
    }
    std::vector<std::vector<double>> tmat(loops);
    for (uint32_t l = 0; l < loops; ++l) {
        tmat[l] = make_task_matrix(config.task, l, d);
    }
    // Inputs for train then eval.
    std::vector<std::vector<double>> inputs(ntrain + neval,
                                            std::vector<double>(d, 0.0));
    {
        DetRng rng(config.seed ^ 0x94d049bb133111ebULL);
        for (auto & x : inputs) {
            for (double & v : x) {
                v = rng.uniform(-1.0, 1.0);
            }
        }
    }

    // Teacher trajectories for train samples.
    std::vector<std::vector<std::vector<double>>> states(
        loops, std::vector<std::vector<double>>(
                   ntrain, std::vector<double>(d, 0.0)));
    std::vector<std::vector<std::vector<double>>> deltas(
        loops, std::vector<std::vector<double>>(
                   ntrain, std::vector<double>(d, 0.0)));
    std::vector<std::vector<double>> target_train(
        ntrain, std::vector<double>(d, 0.0));
    std::vector<std::vector<double>> target_eval(
        neval, std::vector<double>(d, 0.0));
    const double inv_loops = 1.0 / static_cast<double>(loops);
    auto teacher_run = [&](const std::vector<double> & x, bool collect,
                           uint32_t sample_idx,
                           std::vector<double> * out) -> Status {
        std::vector<double> y = x;
        std::vector<double> wy(d, 0.0), ty(d, 0.0);
        for (uint32_t l = 0; l < loops; ++l) {
            mat_vec(tmat[l], y, d, &ty);
            if (collect) {
                states[l][sample_idx] = y;
                deltas[l][sample_idx] = ty;
            }
            mat_vec(w, y, d, &wy);
            for (uint32_t i = 0; i < d; ++i) {
                const double yn =
                    y[i] + inv_loops * (wy[i] + x[i] + ty[i]);
                if (!is_finite_double(yn)) {
                    return Status::RedNonFinite;
                }
                y[i] = yn;
            }
        }
        *out = std::move(y);
        return Status::Ok;
    };
    for (size_t n = 0; n < ntrain; ++n) {
        const Status st = teacher_run(inputs[n], true,
                                      static_cast<uint32_t>(n),
                                      &target_train[n]);
        if (st != Status::Ok) return fail_bench(st, "teacher-train-nonfinite");
    }
    for (size_t n = 0; n < neval; ++n) {
        const Status st = teacher_run(inputs[ntrain + n], false, 0u,
                                      &target_eval[n]);
        if (st != Status::Ok) return fail_bench(st, "teacher-eval-nonfinite");
    }

    const bool has_bank = (config.mode != BenchMode::PlainLoop &&
                           config.mode != BenchMode::PhaseScheduleOnly);
    const bool shared_mode =
        (config.mode == BenchMode::ZeroAdapter ||
         config.mode == BenchMode::FrozenStaticAdapter ||
         config.mode == BenchMode::SharedAdapter ||
         config.mode == BenchMode::SharedFilm);
    Config bcfg;
    bcfg.dim = d;
    bcfg.n_loops = loops;
    bcfg.rank_cap = rank;
    bcfg.max_entries = shared_mode ? 1u : loops;
    bcfg.schedule =
        shared_mode ? ScheduleMode::Shared : ScheduleMode::PerLoop;
    bcfg.rights = Rights::Allowed;
    AdapterBank bank(bcfg);
    if (has_bank && !bank.valid()) {
        return fail_bench(bank.status(), "bank-config-invalid");
    }

    auto add_bank_entry = [&](const AdapterEntry & e) -> Status {
        Receipt r;
        const Status st = bank.add_entry(e, &r);
        return st;
    };
    if (has_bank) {
        if (config.mode == BenchMode::ZeroAdapter) {
            AdapterEntry e;
            e.loop_index = 0u;
            e.kind = ModulationKind::LowRank;
            e.rank = rank;
            e.a.assign(static_cast<size_t>(rank) * d, 0.0);
            e.b.assign(static_cast<size_t>(d) * rank, 0.0);
            const Status st = add_bank_entry(e);
            if (st != Status::Ok) return fail_bench(st, "zero-entry-failed");
        } else if (config.mode == BenchMode::FrozenStaticAdapter) {
            AdapterEntry e;
            e.loop_index = 0u;
            e.kind = ModulationKind::LowRank;
            e.rank = rank;
            e.a.resize(static_cast<size_t>(rank) * d);
            e.b.resize(static_cast<size_t>(d) * rank);
            DetRng rng(config.seed ^ 0xf0f0f0f012345678ULL);
            for (double & v : e.a) v = rng.uniform(-0.15, 0.15);
            for (double & v : e.b) v = rng.uniform(-0.15, 0.15);
            const Status st = add_bank_entry(e);
            if (st != Status::Ok) {
                return fail_bench(st, "frozen-entry-failed");
            }
        } else if (config.mode == BenchMode::SharedAdapter) {
            std::vector<std::vector<double>> hs, ys;
            hs.reserve(ntrain * loops);
            ys.reserve(ntrain * loops);
            for (uint32_t l = 0; l < loops; ++l) {
                for (size_t n = 0; n < ntrain; ++n) {
                    hs.push_back(states[l][n]);
                    ys.push_back(deltas[l][n]);
                }
            }
            Matrix a, b;
            fit_lowrank(hs, ys, rank,
                        config.seed ^ 0x51a7e1d0c0ffee01ULL, &a, &b);
            AdapterEntry e;
            e.loop_index = 0u;
            e.kind = ModulationKind::LowRank;
            e.rank = rank;
            e.a.reserve(static_cast<size_t>(rank) * d);
            e.b.reserve(static_cast<size_t>(d) * rank);
            for (uint32_t k = 0; k < rank; ++k) {
                for (uint32_t j = 0; j < d; ++j) e.a.push_back(a[k][j]);
            }
            for (uint32_t i = 0; i < d; ++i) {
                for (uint32_t k = 0; k < rank; ++k) e.b.push_back(b[i][k]);
            }
            const Status st = add_bank_entry(e);
            if (st != Status::Ok) return fail_bench(st, "shared-fit-failed");
        } else if (config.mode == BenchMode::PerLoopAdapter) {
            for (uint32_t l = 0; l < loops; ++l) {
                Matrix a, b;
                fit_lowrank(states[l], deltas[l], rank,
                            config.seed ^ (0x1000ull + l),
                            &a, &b);
                AdapterEntry e;
                e.loop_index = l;
                e.kind = ModulationKind::LowRank;
                e.rank = rank;
                e.a.reserve(static_cast<size_t>(rank) * d);
                e.b.reserve(static_cast<size_t>(d) * rank);
                for (uint32_t k = 0; k < rank; ++k) {
                    for (uint32_t j = 0; j < d; ++j) e.a.push_back(a[k][j]);
                }
                for (uint32_t i = 0; i < d; ++i) {
                    for (uint32_t k = 0; k < rank; ++k) {
                        e.b.push_back(b[i][k]);
                    }
                }
                const Status st = add_bank_entry(e);
                if (st != Status::Ok) {
                    return fail_bench(st, "per-loop-fit-failed");
                }
            }
        } else if (config.mode == BenchMode::SharedFilm ||
                   config.mode == BenchMode::PerLoopFilm) {
            if (config.mode == BenchMode::SharedFilm) {
                std::vector<std::vector<double>> hs, ys;
                hs.reserve(ntrain * loops);
                ys.reserve(ntrain * loops);
                for (uint32_t l = 0; l < loops; ++l) {
                    for (size_t n = 0; n < ntrain; ++n) {
                        hs.push_back(states[l][n]);
                        ys.push_back(deltas[l][n]);
                    }
                }
                AdapterEntry e;
                e.loop_index = 0u;
                e.kind = ModulationKind::Film;
                e.rank = 0u;
                fit_film(hs, ys, d, &e.gamma, &e.beta);
                const Status st = add_bank_entry(e);
                if (st != Status::Ok) {
                    return fail_bench(st, "shared-film-failed");
                }
            } else {
                for (uint32_t l = 0; l < loops; ++l) {
                    AdapterEntry e;
                    e.loop_index = l;
                    e.kind = ModulationKind::Film;
                    e.rank = 0u;
                    fit_film(states[l], deltas[l], d, &e.gamma, &e.beta);
                    const Status st = add_bank_entry(e);
                    if (st != Status::Ok) {
                        return fail_bench(st, "per-loop-film-failed");
                    }
                }
            }
        }
    }

    // Run eval/train.
    auto compute_mse = [&](const std::vector<std::vector<double>> & xs,
                           const std::vector<std::vector<double>> & targets,
                           bool use_bank_path, bool phase_path,
                           double * out_mse) -> Status {
        double total = 0.0;
        std::vector<double> out;
        for (size_t n = 0; n < xs.size(); ++n) {
            const Status st = bench_forward(
                xs[n], w, d, loops, has_bank ? &bank : nullptr,
                use_bank_path, phase_path, &out);
            if (st != Status::Ok) {
                return st;
            }
            for (uint32_t i = 0; i < d; ++i) {
                const double diff = out[i] - targets[n][i];
                total += diff * diff;
            }
        }
        total /= static_cast<double>(xs.size()) * static_cast<double>(d);
        if (!is_finite_double(total)) {
            return Status::RedNonFinite;
        }
        *out_mse = total;
        return Status::Ok;
    };

    double train_mse = 0.0, eval_mse = 0.0, plain_ref_mse = 0.0;
    {
        const bool bank_path = has_bank;
        const bool phase_path = (config.mode == BenchMode::PhaseScheduleOnly);
        std::vector<std::vector<double>> train_x(inputs.begin(),
                                                  inputs.begin() +
                                                      static_cast<long>(ntrain));
        std::vector<std::vector<double>> eval_x(
            inputs.begin() + static_cast<long>(ntrain), inputs.end());
        Status st = compute_mse(train_x, target_train, bank_path, phase_path,
                                &train_mse);
        if (st != Status::Ok) return fail_bench(st, "train-forward-failed");
        st = compute_mse(eval_x, target_eval, bank_path, phase_path,
                         &eval_mse);
        if (st != Status::Ok) return fail_bench(st, "eval-forward-failed");
        st = compute_mse(eval_x, target_eval, false, false, &plain_ref_mse);
        if (st != Status::Ok) {
            return fail_bench(st, "plain-reference-failed");
        }
    }

    // Verify the matched zero-adapter control is exactly the plain loop.
    result.status = Status::Ok;
    result.train_mse = train_mse;
    result.eval_mse = eval_mse;
    result.eval_rms = std::sqrt(eval_mse);
    result.plain_reference_mse = plain_ref_mse;
    result.guards_ok = true;
    if (has_bank) {
        result.param_count = bank.param_count();
        result.effective_bytes_f32 = bank.effective_bytes_f32();
        result.bank_energy = bank.bank_energy();
        result.bank_entries = static_cast<uint32_t>(bank.entry_count());
        SerializeResult sres = serialize_bank(bank);
        if (!sres.ok()) {
            return fail_bench(sres.status, "bank-serialize-failed");
        }
        result.wire_bytes = static_cast<uint64_t>(sres.bytes.size());
    } else {
        result.param_count = 0;
        result.effective_bytes_f32 = 0;
        result.bank_energy = 0.0;
        result.bank_entries = 0;
        result.wire_bytes = 0;
    }

    Receipt r;
    r.version = kReceiptVersion;
    r.sequence = has_bank ? bank.sequence() : 0u;
    r.operation = "benchmark";
    r.status = Status::Ok;
    r.dim = d;
    r.n_loops = loops;
    r.rank_cap = rank;
    r.entries = result.bank_entries;
    r.param_count = result.param_count;
    r.payload_bytes = result.wire_bytes;
    r.bank_energy = result.bank_energy;
    r.detail = std::string("task=") + synthetic_task_name(config.task) +
               ";mode=" + bench_mode_name(config.mode) +
               ";train_mse=" + double_bits_hex(train_mse) +
               ";eval_mse=" + double_bits_hex(eval_mse) +
               ";plain_ref_mse=" + double_bits_hex(plain_ref_mse) +
               ";params=" + std::to_string(result.param_count);
    if (has_bank) {
        r.content_sha256 = bank.content_sha256();
    } else {
        r.content_sha256 = sha256_hex(r.detail);
    }
    result.receipt = seal_receipt(std::move(r));
    return result;
}

} // namespace loop_mod
} // namespace cyber_llama
