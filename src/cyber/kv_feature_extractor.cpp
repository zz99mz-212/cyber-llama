// Clean-room deterministic KV block/layer feature extractor prototype (R275).
// Classical CPU, C++17 standard library only. No quantum or hardware claim.
// See include/cyber_llama/kv_feature_extractor.hpp for the public contract.

#include "cyber_llama/kv_feature_extractor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace kvfeat {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr long double kEpsLd = 1e-300L;

bool finite_num(double v) noexcept {
    return std::isfinite(v) != 0;
}

double clamp01(double v) noexcept {
    if (!(v > 0.0)) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

double clamp_finite(double v, double lo, double hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double squash_nonneg(long double v) noexcept {
    if (!(v > 0.0L)) return 0.0;
    if (!std::isfinite(v)) return 1.0;
    const long double s = v / (1.0L + v);
    return clamp01(static_cast<double>(s));
}

bool to_finite_double(long double v, double & out) noexcept {
    const long double max_d = static_cast<long double>(std::numeric_limits<double>::max());
    if (!std::isfinite(v) || v > max_d || v < -max_d) return false;
    out = static_cast<double>(v);
    return finite_num(out) != 0;
}

void set_reason(std::string * reason, const char * text) {
    if (reason) *reason = text;
}

KvFeatStatus fail_status(std::string * reason, KvFeatStatus status) {
    set_reason(reason, kv_feat_status_reason(status));
    return status;
}

bool label_valid(const std::string & label) noexcept {
    return label == "SYNTHETIC" || label == "CAPTURED";
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

std::string fmt_double(double v) {
    if (!finite_num(v)) return "0";
    if (v == 0.0) v = 0.0; // canonicalise -0.0
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(17) << v;
    return oss.str();
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20u) out += '?';
                else out += ch;
                break;
        }
    }
    return out;
}

bool parse_u64_dec(const std::string & s, uint64_t & out) noexcept {
    if (s.empty()) return false;
    uint64_t v = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t d = static_cast<uint64_t>(ch - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
        v = v * 10u + d;
    }
    out = v;
    return true;
}

bool hex_lower_exact(const std::string & s, size_t expected_len) noexcept {
    if (s.size() != expected_len) return false;
    for (char ch : s) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (self-contained)
// -----------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24u) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16u) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8u) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void sha256_impl(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t offset = 0;
    while (len - offset >= 64) {
        sha256_compress(state, data + offset);
        offset += 64;
    }
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t remain = len - offset;
    if (remain > 0 && data != nullptr) std::memcpy(tail, data + offset, remain);
    tail[remain] = 0x80u;
    const size_t padded = (remain + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    for (int i = 0; i < 8; ++i) {
        tail[padded - 8 + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
    }
    sha256_compress(state, tail);
    if (padded == 128) sha256_compress(state, tail + 64);
    for (int i = 0; i < 8; ++i) {
        out[i * 4] = static_cast<uint8_t>((state[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xffu);
    }
}

// -----------------------------------------------------------------------------
// Median / robust threshold helpers
// -----------------------------------------------------------------------------

double median_copy(std::vector<double> values) {
    if (values.empty()) return 0.0;
    const size_t n = values.size();
    const size_t mid = n / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
    const double hi = values[mid];
    if (n % 2 == 1) return hi;
    const double lo = *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lo + hi);
}

// Robust upper threshold: med + sigma * 1.4826 * MAD, with deterministic
// fallbacks when the MAD is zero (sparse or piecewise-constant magnitudes).
long double robust_upper_threshold(const std::vector<double> & values,
                                   double sigma) {
    if (values.empty()) return 0.0L;
    const double med = median_copy(values);
    std::vector<double> dev(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        dev[i] = std::fabs(values[i] - med);
    }
    const double mad = median_copy(dev);
    const long double k = static_cast<long double>(sigma);
    if (mad > 0.0) {
        return static_cast<long double>(med) + k * 1.4826L * static_cast<long double>(mad);
    }
    if (med > 0.0) return k * static_cast<long double>(med);
    std::vector<double> nz;
    nz.reserve(values.size());
    for (double v : values) {
        if (v > 0.0) nz.push_back(v);
    }
    if (nz.empty()) return 0.0L;
    const double nzmed = median_copy(nz);
    if (nzmed > 0.0) return k * static_cast<long double>(nzmed);
    return 0.0L;
}

// -----------------------------------------------------------------------------
// Symmetric Jacobi eigensolver (deterministic cyclic sweeps)
// -----------------------------------------------------------------------------

struct EigenResult {
    std::vector<double> values; // descending
    std::vector<double> vectors; // row-major n x n; column k at vectors[i*n+k]
    bool ok = false;
};

EigenResult jacobi_eigen(std::vector<double> a, uint32_t n) {
    EigenResult out;
    if (n == 0 || a.size() != static_cast<size_t>(n) * static_cast<size_t>(n)) return out;
    for (double v : a) {
        if (!finite_num(v)) return out;
    }
    std::vector<double> v(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) v[static_cast<size_t>(i) * n + i] = 1.0;

    const uint32_t max_sweeps = 64;
    for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        long double off = 0.0L;
        long double diag = 0.0L;
        for (uint32_t p = 0; p < n; ++p) {
            const double app = a[static_cast<size_t>(p) * n + p];
            diag += static_cast<long double>(app) * static_cast<long double>(app);
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                off += static_cast<long double>(apq) * static_cast<long double>(apq);
            }
        }
        if (off <= 1e-30L * (diag + 1e-300L)) break;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                double & apq_ref = a[static_cast<size_t>(p) * n + q];
                const double apq = apq_ref;
                if (std::fabs(apq) <= 1e-18 * (std::fabs(a[static_cast<size_t>(p) * n + p]) +
                                               std::fabs(a[static_cast<size_t>(q) * n + q]) + 1e-300)) {
                    continue;
                }
                const double app = a[static_cast<size_t>(p) * n + p];
                const double aqq = a[static_cast<size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                double t = 0.0;
                if (tau >= 0.0) {
                    t = 1.0 / (tau + std::sqrt(1.0 + tau * tau));
                } else {
                    t = -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                }
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                a[static_cast<size_t>(p) * n + p] = app - t * apq;
                a[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                apq_ref = 0.0;
                a[static_cast<size_t>(q) * n + p] = 0.0;
                for (uint32_t k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = a[static_cast<size_t>(k) * n + p];
                    const double akq = a[static_cast<size_t>(k) * n + q];
                    const double nkp = c * akp - s * akq;
                    const double nkq = s * akp + c * akq;
                    a[static_cast<size_t>(k) * n + p] = nkp;
                    a[static_cast<size_t>(p) * n + k] = nkp;
                    a[static_cast<size_t>(k) * n + q] = nkq;
                    a[static_cast<size_t>(q) * n + k] = nkq;
                }
                for (uint32_t i = 0; i < n; ++i) {
                    const double vip = v[static_cast<size_t>(i) * n + p];
                    const double viq = v[static_cast<size_t>(i) * n + q];
                    v[static_cast<size_t>(i) * n + p] = c * vip - s * viq;
                    v[static_cast<size_t>(i) * n + q] = s * vip + c * viq;
                }
            }
        }
    }

    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a_idx, uint32_t b_idx) {
        const double va = a[static_cast<size_t>(a_idx) * n + a_idx];
        const double vb = a[static_cast<size_t>(b_idx) * n + b_idx];
        if (va != vb) return va > vb;
        return a_idx < b_idx;
    });
    out.values.resize(n);
    out.vectors.assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t src = order[k];
        out.values[k] = a[static_cast<size_t>(src) * n + src];
        if (!finite_num(out.values[k])) return EigenResult{};
        for (uint32_t i = 0; i < n; ++i) {
            const double val = v[static_cast<size_t>(i) * n + src];
            if (!finite_num(val)) return EigenResult{};
            out.vectors[static_cast<size_t>(i) * n + k] = val;
        }
    }
    out.ok = true;
    return out;
}

// Orthonormalizes columns stored column-major (col k at cols[k*dim + i]).
// Zero/degenerate columns are dropped; rank is updated and storage compacted.
void mgs_columns(std::vector<double> & cols, uint32_t dim, uint32_t & rank) {
    if (dim == 0 || rank == 0 || cols.size() < static_cast<size_t>(dim) * rank) {
        rank = 0;
        cols.clear();
        return;
    }
    uint32_t kept = 0;
    for (uint32_t k = 0; k < rank; ++k) {
        std::vector<double> v(dim);
        for (uint32_t i = 0; i < dim; ++i) v[i] = cols[static_cast<size_t>(k) * dim + i];
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t j = 0; j < kept; ++j) {
                long double dot = 0.0L;
                for (uint32_t i = 0; i < dim; ++i) {
                    dot += static_cast<long double>(cols[static_cast<size_t>(j) * dim + i]) *
                           static_cast<long double>(v[i]);
                }
                const double d = static_cast<double>(dot);
                for (uint32_t i = 0; i < dim; ++i) {
                    v[i] -= d * cols[static_cast<size_t>(j) * dim + i];
                }
            }
        }
        long double norm2 = 0.0L;
        for (double x : v) norm2 += static_cast<long double>(x) * static_cast<long double>(x);
        if (!(norm2 > 1e-24L)) continue;
        const long double inv = 1.0L / std::sqrt(norm2);
        for (uint32_t i = 0; i < dim; ++i) {
            const double val = static_cast<double>(static_cast<long double>(v[i]) * inv);
            cols[static_cast<size_t>(kept) * dim + i] = val;
        }
        ++kept;
    }
    rank = kept;
    cols.resize(static_cast<size_t>(dim) * rank);
}

// -----------------------------------------------------------------------------
// Subspace / spectral extraction helpers
// -----------------------------------------------------------------------------

struct Subspace {
    uint32_t dim = 0;
    uint32_t rank = 0;
    std::vector<double> cols; // column-major: col k at cols[k*dim + i]
};

struct SpectralOutcome {
    KvFeatStatus status = KvFeatStatus::NoDataSpectral;
    std::vector<double> normalized_eigenvalues;
    Subspace subspace;
    bool approximate = false;
    std::string method;
};

double lcg_next(uint64_t & state) noexcept {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t hi = static_cast<uint32_t>(state >> 33);
    return (static_cast<double>(hi) / 2147483648.0) - 1.0; // [-1, 1)
}

SpectralOutcome spectral_decompose(const std::vector<double> & y_norm,
                                   uint32_t rows,
                                   uint32_t cols,
                                   const KvFeatConfig & cfg) {
    SpectralOutcome out;
    const uint32_t m = std::min<uint32_t>(rows > 0 ? rows - 1 : 0, cols);
    if (m == 0) {
        out.status = KvFeatStatus::NoDataZeroVariance;
        return out;
    }
    const bool use_cov = (cols <= cfg.max_jacobi_dim) &&
                         (cols <= rows - 1 || rows - 1 > cfg.max_jacobi_dim);
    const bool use_row_gram = !use_cov && (rows <= cfg.max_jacobi_dim);
    uint32_t desired_rank = std::min<uint32_t>(cfg.subspace_rank, m);
    if (desired_rank >= cols && cols > 1) desired_rank = cols - 1;
    if (desired_rank == 0) desired_rank = 1;

    if (use_cov) {
        std::vector<double> c(static_cast<size_t>(cols) * cols, 0.0);
        for (uint32_t i = 0; i < rows; ++i) {
            const double * row = y_norm.data() + static_cast<size_t>(i) * cols;
            for (uint32_t a = 0; a < cols; ++a) {
                if (row[a] == 0.0) continue;
                for (uint32_t b = a; b < cols; ++b) {
                    c[static_cast<size_t>(a) * cols + b] += row[a] * row[b];
                }
            }
        }
        for (uint32_t a = 0; a < cols; ++a) {
            for (uint32_t b = 0; b < a; ++b) {
                c[static_cast<size_t>(a) * cols + b] = c[static_cast<size_t>(b) * cols + a];
            }
        }
        for (double v : c) {
            if (!finite_num(v)) {
                out.status = KvFeatStatus::RedOverflow;
                return out;
            }
        }
        EigenResult er = jacobi_eigen(c, cols);
        if (!er.ok) {
            out.status = KvFeatStatus::RedOverflow;
            return out;
        }
        std::vector<double> p(m, 0.0);
        long double sum = 0.0L;
        for (uint32_t k = 0; k < m; ++k) {
            const double lam = er.values[k] > 0.0 ? er.values[k] : 0.0;
            p[k] = lam;
            sum += static_cast<long double>(lam);
        }
        if (!(sum > 0.0L)) {
            out.status = KvFeatStatus::NoDataSpectral;
            return out;
        }
        for (double & v : p) v = static_cast<double>(static_cast<long double>(v) / sum);
        uint32_t avail = 0;
        for (uint32_t k = 0; k < m; ++k) {
            if (er.values[k] > 1e-12) ++avail;
        }
        uint32_t r = std::min<uint32_t>(desired_rank, avail);
        if (r == 0) r = 1;
        Subspace sub;
        sub.dim = cols;
        sub.rank = r;
        sub.cols.assign(static_cast<size_t>(cols) * r, 0.0);
        for (uint32_t k = 0; k < r; ++k) {
            for (uint32_t i = 0; i < cols; ++i) {
                sub.cols[static_cast<size_t>(k) * cols + i] =
                        er.vectors[static_cast<size_t>(i) * cols + k];
            }
        }
        uint32_t actual_rank = sub.rank;
        mgs_columns(sub.cols, sub.dim, actual_rank);
        sub.rank = actual_rank;
        out.status = KvFeatStatus::Ok;
        out.normalized_eigenvalues = std::move(p);
        out.subspace = std::move(sub);
        out.approximate = false;
        out.method = "jacobi-full";
        return out;
    }

    if (use_row_gram) {
        std::vector<double> g(static_cast<size_t>(rows) * rows, 0.0);
        for (uint32_t i = 0; i < rows; ++i) {
            const double * ri = y_norm.data() + static_cast<size_t>(i) * cols;
            for (uint32_t j = i; j < rows; ++j) {
                const double * rj = y_norm.data() + static_cast<size_t>(j) * cols;
                long double dot = 0.0L;
                for (uint32_t d = 0; d < cols; ++d) {
                    dot += static_cast<long double>(ri[d]) * static_cast<long double>(rj[d]);
                }
                const double val = static_cast<double>(dot);
                if (!finite_num(val)) {
                    out.status = KvFeatStatus::RedOverflow;
                    return out;
                }
                g[static_cast<size_t>(i) * rows + j] = val;
                g[static_cast<size_t>(j) * rows + i] = val;
            }
        }
        EigenResult er = jacobi_eigen(g, rows);
        if (!er.ok) {
            out.status = KvFeatStatus::RedOverflow;
            return out;
        }
        std::vector<double> p(m, 0.0);
        long double sum = 0.0L;
        for (uint32_t k = 0; k < m; ++k) {
            const double lam = er.values[k] > 0.0 ? er.values[k] : 0.0;
            p[k] = lam;
            sum += static_cast<long double>(lam);
        }
        if (!(sum > 0.0L)) {
            out.status = KvFeatStatus::NoDataSpectral;
            return out;
        }
        for (double & v : p) v = static_cast<double>(static_cast<long double>(v) / sum);

        // Map row-space eigenvectors to column space: v = Y^T u / sqrt(lambda).
        std::vector<double> basis;
        uint32_t basis_rank = 0;
        const uint32_t r_target = std::min<uint32_t>({desired_rank, m, cols});
        for (uint32_t k = 0; k < er.values.size() && basis_rank < r_target; ++k) {
            const double lam = er.values[k] > 1e-12 ? er.values[k] : 0.0;
            if (!(lam > 0.0)) continue;
            const double inv_sqrt = 1.0 / std::sqrt(lam);
            basis.resize(static_cast<size_t>(basis_rank + 1) * cols);
            double * dst = basis.data() + static_cast<size_t>(basis_rank) * cols;
            for (uint32_t d = 0; d < cols; ++d) {
                long double acc = 0.0L;
                for (uint32_t i = 0; i < rows; ++i) {
                    acc += static_cast<long double>(y_norm[static_cast<size_t>(i) * cols + d]) *
                           static_cast<long double>(er.vectors[static_cast<size_t>(i) * rows + k]);
                }
                dst[d] = static_cast<double>(acc * static_cast<long double>(inv_sqrt));
                if (!finite_num(dst[d])) {
                    out.status = KvFeatStatus::RedOverflow;
                    return out;
                }
            }
            ++basis_rank;
        }
        uint32_t actual_rank = basis_rank;
        mgs_columns(basis, cols, actual_rank);
        Subspace sub;
        sub.dim = cols;
        sub.rank = actual_rank;
        sub.cols = std::move(basis);
        out.status = KvFeatStatus::Ok;
        out.normalized_eigenvalues = std::move(p);
        out.subspace = std::move(sub);
        out.approximate = false;
        out.method = "jacobi-row-gram";
        return out;
    }

    // Bounded deterministic subspace iteration for top-R eigenpairs of Y^T Y.
    uint32_t r_power = std::min<uint32_t>(
            {16u, std::max<uint32_t>({8u, cfg.top_k, cfg.subspace_rank}), m});
    if (r_power > cols) r_power = cols;
    if (r_power == 0) {
        out.status = KvFeatStatus::NoDataSpectral;
        return out;
    }
    std::vector<uint32_t> active_cols(cols);
    for (uint32_t i = 0; i < cols; ++i) active_cols[i] = i;

    uint32_t r = r_power;
    std::vector<double> v_basis(static_cast<size_t>(r) * cols, 0.0);
    uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
    for (uint32_t k = 0; k < r; ++k) {
        for (uint32_t i = 0; i < cols; ++i) {
            v_basis[static_cast<size_t>(k) * cols + i] = lcg_next(rng_state);
        }
    }
    mgs_columns(v_basis, cols, r);
    if (r == 0) {
        out.status = KvFeatStatus::NoDataSpectral;
        return out;
    }

    for (uint32_t iter = 0; iter < cfg.power_iterations; ++iter) {
        std::vector<double> z(static_cast<size_t>(rows) * r, 0.0);
        for (uint32_t i = 0; i < rows; ++i) {
            const double * yi = y_norm.data() + static_cast<size_t>(i) * cols;
            for (uint32_t k = 0; k < r; ++k) {
                const double * vk = v_basis.data() + static_cast<size_t>(k) * cols;
                long double acc = 0.0L;
                for (uint32_t d = 0; d < cols; ++d) {
                    acc += static_cast<long double>(yi[d]) * static_cast<long double>(vk[d]);
                }
                const double val = static_cast<double>(acc);
                if (!finite_num(val)) {
                    out.status = KvFeatStatus::RedOverflow;
                    return out;
                }
                z[static_cast<size_t>(i) * r + k] = val;
            }
        }
        std::vector<double> w(static_cast<size_t>(r) * cols, 0.0);
        for (uint32_t k = 0; k < r; ++k) {
            double * wk = w.data() + static_cast<size_t>(k) * cols;
            for (uint32_t d = 0; d < cols; ++d) {
                long double acc = 0.0L;
                for (uint32_t i = 0; i < rows; ++i) {
                    acc += static_cast<long double>(y_norm[static_cast<size_t>(i) * cols + d]) *
                           static_cast<long double>(z[static_cast<size_t>(i) * r + k]);
                }
                wk[d] = static_cast<double>(acc);
                if (!finite_num(wk[d])) {
                    out.status = KvFeatStatus::RedOverflow;
                    return out;
                }
            }
        }
        uint32_t next_r = r;
        mgs_columns(w, cols, next_r);
        if (next_r == 0) {
            out.status = KvFeatStatus::NoDataSpectral;
            return out;
        }
        r = next_r;
        v_basis = std::move(w);
    }

    std::vector<double> z(static_cast<size_t>(rows) * r, 0.0);
    for (uint32_t i = 0; i < rows; ++i) {
        const double * yi = y_norm.data() + static_cast<size_t>(i) * cols;
        for (uint32_t k = 0; k < r; ++k) {
            const double * vk = v_basis.data() + static_cast<size_t>(k) * cols;
            long double acc = 0.0L;
            for (uint32_t d = 0; d < cols; ++d) {
                acc += static_cast<long double>(yi[d]) * static_cast<long double>(vk[d]);
            }
            z[static_cast<size_t>(i) * r + k] = static_cast<double>(acc);
        }
    }
    std::vector<double> h(static_cast<size_t>(r) * r, 0.0);
    for (uint32_t a = 0; a < r; ++a) {
        for (uint32_t b = a; b < r; ++b) {
            long double acc = 0.0L;
            for (uint32_t i = 0; i < rows; ++i) {
                acc += static_cast<long double>(z[static_cast<size_t>(i) * r + a]) *
                       static_cast<long double>(z[static_cast<size_t>(i) * r + b]);
            }
            const double val = static_cast<double>(acc);
            if (!finite_num(val)) {
                out.status = KvFeatStatus::RedOverflow;
                return out;
            }
            h[static_cast<size_t>(a) * r + b] = val;
            h[static_cast<size_t>(b) * r + a] = val;
        }
    }
    EigenResult er = jacobi_eigen(h, r);
    if (!er.ok) {
        out.status = KvFeatStatus::RedOverflow;
        return out;
    }
    std::vector<double> ritz(static_cast<size_t>(r) * cols, 0.0);
    for (uint32_t k = 0; k < r; ++k) {
        double * dst = ritz.data() + static_cast<size_t>(k) * cols;
        for (uint32_t d = 0; d < cols; ++d) {
            long double acc = 0.0L;
            for (uint32_t j = 0; j < r; ++j) {
                acc += static_cast<long double>(v_basis[static_cast<size_t>(j) * cols + d]) *
                       static_cast<long double>(er.vectors[static_cast<size_t>(j) * r + k]);
            }
            dst[d] = static_cast<double>(acc);
            if (!finite_num(dst[d])) {
                out.status = KvFeatStatus::RedOverflow;
                return out;
            }
        }
    }
    uint32_t actual_rank = r;
    mgs_columns(ritz, cols, actual_rank);
    if (actual_rank == 0) {
        out.status = KvFeatStatus::NoDataSpectral;
        return out;
    }
    r = actual_rank;

    std::vector<double> p(m, 0.0);
    long double sum_r = 0.0L;
    for (uint32_t k = 0; k < r && k < m; ++k) {
        const double lam = er.values[k] > 0.0 ? er.values[k] : 0.0;
        p[k] = lam;
        sum_r += static_cast<long double>(lam);
    }
    if (sum_r > 1.0L) sum_r = 1.0L;
    if (m > r) {
        const long double tail = (1.0L - sum_r) / static_cast<long double>(m - r);
        for (uint32_t k = r; k < m; ++k) p[k] = static_cast<double>(tail > 0.0L ? tail : 0.0L);
    }
    long double total = 0.0L;
    for (double x : p) total += static_cast<long double>(x);
    if (!(total > 0.0L)) {
        out.status = KvFeatStatus::NoDataSpectral;
        return out;
    }
    for (double & x : p) x = static_cast<double>(static_cast<long double>(x) / total);

    Subspace sub;
    sub.dim = cols;
    sub.rank = std::min<uint32_t>(desired_rank, r);
    sub.cols.assign(ritz.begin(), ritz.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(sub.rank) * cols));
    out.status = KvFeatStatus::Ok;
    out.normalized_eigenvalues = std::move(p);
    out.subspace = std::move(sub);
    out.approximate = true;
    out.method = "subspace-iteration";
    (void)active_cols;
    return out;
}

struct PrincipalSummary {
    double correlation = 0.0;
    double overlap = 0.0;
    double angle_mean = 0.0;
    double grassmann = 0.0;
};

bool principal_summary(const Subspace & a, const Subspace & b, PrincipalSummary & out) {
    if (a.dim == 0 || b.dim == 0 || a.dim != b.dim || a.rank == 0 || b.rank == 0) return false;
    if (a.cols.size() != static_cast<size_t>(a.dim) * a.rank ||
        b.cols.size() != static_cast<size_t>(b.dim) * b.rank) return false;
    const uint32_t dim = a.dim;
    const uint32_t ra = a.rank;
    const uint32_t rb = b.rank;
    // M = A^T B (ra x rb)
    std::vector<double> m(static_cast<size_t>(ra) * rb, 0.0);
    for (uint32_t i = 0; i < ra; ++i) {
        const double * ai = a.cols.data() + static_cast<size_t>(i) * dim;
        for (uint32_t j = 0; j < rb; ++j) {
            const double * bj = b.cols.data() + static_cast<size_t>(j) * dim;
            long double acc = 0.0L;
            for (uint32_t d = 0; d < dim; ++d) {
                acc += static_cast<long double>(ai[d]) * static_cast<long double>(bj[d]);
            }
            const double val = static_cast<double>(acc);
            if (!finite_num(val)) return false;
            m[static_cast<size_t>(i) * rb + j] = val;
        }
    }
    // S = M^T M (rb x rb)
    std::vector<double> s(static_cast<size_t>(rb) * rb, 0.0);
    for (uint32_t i = 0; i < rb; ++i) {
        for (uint32_t j = i; j < rb; ++j) {
            long double acc = 0.0L;
            for (uint32_t k = 0; k < ra; ++k) {
                acc += static_cast<long double>(m[static_cast<size_t>(k) * rb + i]) *
                       static_cast<long double>(m[static_cast<size_t>(k) * rb + j]);
            }
            const double val = static_cast<double>(acc);
            if (!finite_num(val)) return false;
            s[static_cast<size_t>(i) * rb + j] = val;
            s[static_cast<size_t>(j) * rb + i] = val;
        }
    }
    EigenResult er = jacobi_eigen(s, rb);
    if (!er.ok) return false;
    const uint32_t r = std::min(ra, rb);
    long double corr = 0.0L, overlap = 0.0L, angle = 0.0L, grass = 0.0L;
    for (uint32_t k = 0; k < r; ++k) {
        const double lam = clamp_finite(er.values[k], 0.0, 1.0);
        const double cosv = std::sqrt(lam);
        const double ang = std::acos(clamp_finite(cosv, 0.0, 1.0));
        corr += static_cast<long double>(cosv);
        overlap += static_cast<long double>(lam);
        angle += static_cast<long double>(ang);
        grass += static_cast<long double>(ang) * static_cast<long double>(ang);
    }
    const long double inv_r = 1.0L / static_cast<long double>(r);
    const long double half_pi = static_cast<long double>(kPi) * 0.5L;
    out.correlation = clamp01(static_cast<double>(corr * inv_r));
    out.overlap = clamp01(static_cast<double>(overlap * inv_r));
    out.angle_mean = clamp01(static_cast<double>((angle * inv_r) / half_pi));
    const long double g = std::sqrt(grass * inv_r) / half_pi;
    out.grassmann = clamp01(static_cast<double>(g));
    if (!finite_num(out.correlation) || !finite_num(out.overlap) ||
        !finite_num(out.angle_mean) || !finite_num(out.grassmann)) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Shape / input validation
// -----------------------------------------------------------------------------

KvFeatStatus validate_dims(uint32_t rows,
                           uint32_t cols,
                           uint32_t heads,
                           uint32_t head_dim,
                           uint64_t max_elements,
                           uint64_t & elements_out,
                           std::string * reason) {
    if (rows == 0 || cols == 0) return fail_status(reason, KvFeatStatus::NoDataEmpty);
    if (heads == 0 || head_dim == 0) return fail_status(reason, KvFeatStatus::NoDataShape);
    if (rows > kKvFeatMaxRows || cols > kKvFeatMaxCols ||
        heads > kKvFeatMaxHeads || head_dim > kKvFeatMaxHeadDim) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    uint64_t hc = 0;
    if (!mul_u64(heads, head_dim, hc) || hc != cols) {
        return fail_status(reason, KvFeatStatus::NoDataShape);
    }
    uint64_t elems = 0;
    if (!mul_u64(rows, cols, elems)) return fail_status(reason, KvFeatStatus::NoDataOverflow);
    if (elems == 0 || elems > max_elements || elems > kKvFeatHardMaxElements) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    elements_out = elems;
    return KvFeatStatus::Ok;
}

KvFeatStatus validate_attention(const std::vector<double> & weights,
                                uint32_t rows,
                                std::string * reason) {
    if (weights.empty()) return KvFeatStatus::Ok;
    if (rows == 0 || weights.size() != rows) {
        return fail_status(reason, KvFeatStatus::NoDataInvalidAttention);
    }
    long double sum = 0.0L;
    for (double w : weights) {
        if (!finite_num(w) || w < 0.0) {
            return fail_status(reason, KvFeatStatus::NoDataInvalidAttention);
        }
        sum += static_cast<long double>(w);
    }
    if (!(sum > 0.0L)) return fail_status(reason, KvFeatStatus::NoDataInvalidAttention);
    return KvFeatStatus::Ok;
}

KvFeatStatus validate_matrix_status(const KvFeatMatrix & matrix,
                                    const KvFeatConfig & config,
                                    uint64_t & elements_out,
                                    std::string * reason) {
    if (!kv_feat_config_valid(config, reason)) {
        return KvFeatStatus::NoDataInvalidConfig;
    }
    uint64_t elems = 0;
    KvFeatStatus st = validate_dims(matrix.rows, matrix.cols, matrix.heads, matrix.head_dim,
                                    config.max_elements, elems, reason);
    if (st != KvFeatStatus::Ok) return st;
    if (matrix.data.size() != static_cast<size_t>(elems)) {
        return fail_status(reason, KvFeatStatus::NoDataShape);
    }
    for (double v : matrix.data) {
        if (!finite_num(v)) return fail_status(reason, KvFeatStatus::NoDataNonFinite);
    }
    elements_out = elems;
    return KvFeatStatus::Ok;
}

KvFeatStatus validate_capture_status(const KvFeatCapture & capture,
                                     const KvFeatConfig & config,
                                     std::string * reason) {
    if (!kv_feat_config_valid(config, reason)) {
        return KvFeatStatus::NoDataInvalidConfig;
    }
    if (!label_valid(capture.source_label)) {
        return fail_status(reason, KvFeatStatus::NoDataInvalidInput);
    }
    if (capture.layers == 0) return fail_status(reason, KvFeatStatus::NoDataEmpty);
    if (capture.layers > kKvFeatMaxLayers) return fail_status(reason, KvFeatStatus::NoDataBounds);
    if (capture.tokens == 0) return fail_status(reason, KvFeatStatus::NoDataEmpty);
    if (capture.heads == 0 || capture.head_dim == 0) {
        return fail_status(reason, KvFeatStatus::NoDataShape);
    }
    if (capture.heads > kKvFeatMaxHeads || capture.head_dim > kKvFeatMaxHeadDim) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    uint64_t cols_u64 = 0;
    if (!mul_u64(capture.heads, capture.head_dim, cols_u64) ||
        cols_u64 > kKvFeatMaxCols || cols_u64 > std::numeric_limits<uint32_t>::max()) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    const uint32_t cols = static_cast<uint32_t>(cols_u64);
    uint64_t per_block = 0;
    KvFeatStatus st = validate_dims(capture.tokens, cols, capture.heads, capture.head_dim,
                                    config.max_elements, per_block, reason);
    if (st != KvFeatStatus::Ok) return st;

    if (capture.key.size() != capture.layers || capture.value.size() != capture.layers) {
        return fail_status(reason, KvFeatStatus::NoDataShape);
    }
    uint64_t total_elems = 0;
    for (uint32_t l = 0; l < capture.layers; ++l) {
        for (int s = 0; s < 2; ++s) {
            const KvFeatMatrix & m = (s == 0) ? capture.key[l] : capture.value[l];
            if (m.rows != capture.tokens || m.cols != cols ||
                m.heads != capture.heads || m.head_dim != capture.head_dim) {
                return fail_status(reason, KvFeatStatus::NoDataShape);
            }
            uint64_t elems = 0;
            st = validate_matrix_status(m, config, elems, reason);
            if (st != KvFeatStatus::Ok) return st;
            if (!add_u64(total_elems, elems, total_elems) ||
                total_elems > kKvFeatHardMaxTotalElements) {
                return fail_status(reason, KvFeatStatus::NoDataBounds);
            }
        }
    }

    if (!capture.attention.empty()) {
        if (capture.attention.size() != capture.layers) {
            return fail_status(reason, KvFeatStatus::NoDataInvalidAttention);
        }
        const bool first_present = !capture.attention[0].empty();
        for (uint32_t l = 0; l < capture.layers; ++l) {
            const bool present = !capture.attention[l].empty();
            if (present != first_present) {
                return fail_status(reason, KvFeatStatus::NoDataInvalidAttention);
            }
            if (present) {
                st = validate_attention(capture.attention[l], capture.tokens, reason);
                if (st != KvFeatStatus::Ok) return st;
            }
        }
    }
    return KvFeatStatus::Ok;
}

void reset_result(KvFeatResult & out, KvFeatStatus status, const std::string & reason) {
    out = KvFeatResult{};
    out.status = status;
    out.reason = reason;
}

KvFeatStatus fail_result(KvFeatResult & out, KvFeatStatus st, std::string * reason) {
    const std::string r = kv_feat_status_reason(st);
    set_reason(reason, r.c_str());
    reset_result(out, st, r);
    return st;
}

// -----------------------------------------------------------------------------
// Feature computation helpers
// -----------------------------------------------------------------------------

void spectral_features_from_spectrum(const std::vector<double> & p,
                                     const KvFeatConfig & cfg,
                                     KvFeatBlockFeatures & f) {
    const size_t m = p.size();
    if (m == 0) return;
    long double h = 0.0L;
    long double sum_p = 0.0L;
    long double sum_p2 = 0.0L;
    double max_p = 0.0;
    for (double v : p) {
        const double pv = clamp01(v);
        sum_p += static_cast<long double>(pv);
        if (pv > 0.0) {
            h -= static_cast<long double>(pv) * std::log(static_cast<long double>(pv));
        }
        sum_p2 += static_cast<long double>(pv) * static_cast<long double>(pv);
        if (pv > max_p) max_p = pv;
    }
    if (!(sum_p > 0.0L) || !(sum_p2 > 0.0L)) return;
    const long double log_m = std::log(static_cast<long double>(m));
    const long double h_norm = (m > 1) ? h / log_m : 0.0L;
    f.spectral_entropy = clamp01(static_cast<double>(h_norm));
    f.effective_rank = clamp01(static_cast<double>(std::exp(h) / static_cast<long double>(m)));
    f.participation_ratio = clamp01(static_cast<double>((1.0L / sum_p2) / static_cast<long double>(m)));
    f.stable_rank = (max_p > 0.0)
            ? clamp01(static_cast<double>((1.0L / static_cast<long double>(max_p)) /
                                          static_cast<long double>(m)))
            : 0.0;

    const double thresh = cfg.numerical_rank_rel / static_cast<double>(m);
    uint32_t num_rank = 0;
    for (double v : p) {
        if (v > thresh) ++num_rank;
    }
    f.numerical_rank = clamp01(static_cast<double>(num_rank) / static_cast<double>(m));

    auto top_sum = [&](size_t k) -> double {
        const size_t lim = std::min(k, m);
        long double acc = 0.0L;
        for (size_t i = 0; i < lim; ++i) acc += static_cast<long double>(clamp01(p[i]));
        return clamp01(static_cast<double>(acc));
    };
    f.top1_energy = top_sum(1);
    f.top2_energy = top_sum(2);
    f.top4_energy = top_sum(4);
    f.top8_energy = top_sum(8);
    f.topk_energy = top_sum(static_cast<size_t>(cfg.top_k));
}

bool compute_head_sharing(const std::vector<double> & y_norm,
                          uint32_t rows,
                          uint32_t cols,
                          uint32_t heads,
                          uint32_t head_dim,
                          double & out_share) {
    out_share = 0.0;
    if (heads < 2 || head_dim < 2) return false;
    // Bounded work guards: covariance memory and pairwise/row operations.
    uint64_t cov_elems = 0;
    if (!mul_u64(heads, static_cast<uint64_t>(head_dim) * head_dim, cov_elems) ||
        cov_elems > (1ull << 22)) {
        return false;
    }
    uint64_t pair_ops = 0;
    if (!mul_u64(cols, cols, pair_ops) || pair_ops > (1ull << 24)) return false;
    uint64_t row_ops = 0;
    if (!mul_u64(rows, static_cast<uint64_t>(cols) * head_dim, row_ops) ||
        row_ops > (1ull << 26)) {
        return false;
    }
    const size_t hd2 = static_cast<size_t>(head_dim) * head_dim;
    std::vector<double> norm_cov(static_cast<size_t>(heads) * hd2, 0.0);
    std::vector<uint8_t> nonzero(heads, 0);
    for (uint32_t h = 0; h < heads; ++h) {
        const uint32_t col0 = h * head_dim;
        std::vector<double> c(hd2, 0.0);
        for (uint32_t i = 0; i < rows; ++i) {
            const double * row = y_norm.data() + static_cast<size_t>(i) * cols + col0;
            for (uint32_t a = 0; a < head_dim; ++a) {
                if (row[a] == 0.0) continue;
                for (uint32_t b = a; b < head_dim; ++b) {
                    c[static_cast<size_t>(a) * head_dim + b] += row[a] * row[b];
                }
            }
        }
        for (uint32_t a = 0; a < head_dim; ++a) {
            for (uint32_t b = 0; b < a; ++b) {
                c[static_cast<size_t>(a) * head_dim + b] = c[static_cast<size_t>(b) * head_dim + a];
            }
        }
        long double norm2 = 0.0L;
        bool finite = true;
        for (double v : c) {
            if (!finite_num(v)) finite = false;
            norm2 += static_cast<long double>(v) * static_cast<long double>(v);
        }
        if (!finite) return false;
        double * dst = norm_cov.data() + static_cast<size_t>(h) * hd2;
        if (norm2 > 1e-30L) {
            const long double inv = 1.0L / std::sqrt(norm2);
            for (size_t idx = 0; idx < hd2; ++idx) {
                dst[idx] = static_cast<double>(static_cast<long double>(c[idx]) * inv);
            }
            nonzero[h] = 1;
        }
    }
    long double acc = 0.0L;
    uint64_t pairs = 0;
    for (uint32_t a = 0; a < heads; ++a) {
        for (uint32_t b = a + 1; b < heads; ++b) {
            double sim = 0.0;
            if (nonzero[a] && nonzero[b]) {
                long double dot = 0.0L;
                const double * ca = norm_cov.data() + static_cast<size_t>(a) * hd2;
                const double * cb = norm_cov.data() + static_cast<size_t>(b) * hd2;
                for (size_t idx = 0; idx < hd2; ++idx) {
                    dot += static_cast<long double>(ca[idx]) * static_cast<long double>(cb[idx]);
                }
                sim = static_cast<double>(dot);
            }
            if (!finite_num(sim)) return false;
            acc += static_cast<long double>(clamp_finite(sim, 0.0, 1.0));
            ++pairs;
        }
    }
    if (pairs == 0) return false;
    out_share = clamp01(static_cast<double>(acc / static_cast<long double>(pairs)));
    return true;
}

void block_vector_dims(const KvFeatBlockFeatures & b,
                       std::array<double, kKvFeatVectorDim> & vec) {
    const auto set = [&](KvFeatDim d, double v) {
        vec[static_cast<size_t>(d)] = clamp01(v);
    };
    set(KvFeatDim::EffectiveRank, b.effective_rank);
    set(KvFeatDim::SpectralEntropy, b.spectral_entropy);
    set(KvFeatDim::ParticipationRatio, b.participation_ratio);
    set(KvFeatDim::StableRank, b.stable_rank);
    set(KvFeatDim::Top1Energy, b.top1_energy);
    set(KvFeatDim::Top2Energy, b.top2_energy);
    set(KvFeatDim::Top4Energy, b.top4_energy);
    set(KvFeatDim::Top8Energy, b.top8_energy);
    set(KvFeatDim::TopKEnergy, b.topk_energy);
    set(KvFeatDim::NumericalRank, b.numerical_rank);
    set(KvFeatDim::OutlierChannelRatio, b.outlier_channel_ratio);
    set(KvFeatDim::OutlierCoordinateRatio, b.outlier_coordinate_ratio);
    set(KvFeatDim::ValueEntropy, b.value_entropy);
    set(KvFeatDim::VarianceCV, b.variance_cv);
    set(KvFeatDim::RowVarianceCV, b.row_variance_cv);
    set(KvFeatDim::DynamicRangeRel, b.dynamic_range_rel);
    set(KvFeatDim::ZeroRatio, b.zero_ratio);
    set(KvFeatDim::SparsityRatio, b.sparsity_ratio);
    set(KvFeatDim::AttentionSensitivity, b.attention_sensitivity);
    set(KvFeatDim::AttentionEnergyTV, b.attention_energy_tv);
    set(KvFeatDim::AttentionEntropy, b.attention_entropy);
    set(KvFeatDim::TokenNormCV, b.token_norm_cv);
}

struct BlockInternal {
    KvFeatBlockFeatures features;
    Subspace subspace;
};

KvFeatStatus extract_block_internal(const KvFeatMatrix & matrix,
                                    const std::vector<double> & attention_weights,
                                    const KvFeatConfig & config,
                                    uint32_t layer_index,
                                    KvFeatStream stream,
                                    BlockInternal & out,
                                    std::string * reason) {
    if (!kv_feat_config_valid(config, reason)) {
        return fail_status(reason, KvFeatStatus::NoDataInvalidConfig);
    }
    uint64_t elems = 0;
    KvFeatStatus st = validate_matrix_status(matrix, config, elems, reason);
    if (st != KvFeatStatus::Ok) return st;
    st = validate_attention(attention_weights, matrix.rows, reason);
    if (st != KvFeatStatus::Ok) return st;
    if (!label_valid(config.source_label)) {
        return fail_status(reason, KvFeatStatus::NoDataInvalidConfig);
    }

    const uint32_t rows = matrix.rows;
    const uint32_t cols = matrix.cols;
    const std::vector<double> & data = matrix.data;
    const size_t n_elems = static_cast<size_t>(elems);

    long double sum = 0.0L, sum_abs = 0.0L, sumsq = 0.0L;
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    double max_abs = 0.0;
    uint64_t zero_count = 0;
    for (double x : data) {
        sum += static_cast<long double>(x);
        sum_abs += static_cast<long double>(std::fabs(x));
        sumsq += static_cast<long double>(x) * static_cast<long double>(x);
        if (x < min_v) min_v = x;
        if (x > max_v) max_v = x;
        const double ax = std::fabs(x);
        if (ax > max_abs) max_abs = ax;
        if (x == 0.0) ++zero_count;
    }
    if (!std::isfinite(sum) || !std::isfinite(sum_abs) || !std::isfinite(sumsq)) {
        return fail_status(reason, KvFeatStatus::RedOverflow);
    }

    // Column means and centered energy (long double accumulation).
    std::vector<long double> col_sum(cols, 0.0L);
    for (uint32_t i = 0; i < rows; ++i) {
        const double * row = data.data() + static_cast<size_t>(i) * cols;
        for (uint32_t j = 0; j < cols; ++j) {
            col_sum[j] += static_cast<long double>(row[j]);
        }
    }
    std::vector<long double> col_mean(cols, 0.0L);
    for (uint32_t j = 0; j < cols; ++j) {
        col_mean[j] = col_sum[j] / static_cast<long double>(rows);
    }
    std::vector<double> y_norm(n_elems, 0.0);
    long double centered_energy = 0.0L;
    for (uint32_t i = 0; i < rows; ++i) {
        const double * row = data.data() + static_cast<size_t>(i) * cols;
        for (uint32_t j = 0; j < cols; ++j) {
            const long double diff = static_cast<long double>(row[j]) - col_mean[j];
            centered_energy += diff * diff;
            if (!std::isfinite(diff)) {
                return fail_status(reason, KvFeatStatus::RedOverflow);
            }
            y_norm[static_cast<size_t>(i) * cols + j] = static_cast<double>(diff);
        }
    }
    if (!(centered_energy > 0.0L) || !(sumsq > 0.0L) ||
        centered_energy <= 1e-24L * sumsq) {
        return fail_status(reason, KvFeatStatus::NoDataZeroVariance);
    }
    const long double inv_center = 1.0L / std::sqrt(centered_energy);
    if (!std::isfinite(inv_center)) {
        return fail_status(reason, KvFeatStatus::RedOverflow);
    }
    for (double & v : y_norm) {
        const double nv = static_cast<double>(static_cast<long double>(v) * inv_center);
        if (!finite_num(nv)) return fail_status(reason, KvFeatStatus::RedOverflow);
        v = nv;
    }

    KvFeatBlockFeatures f;
    f.layer = layer_index;
    f.stream = stream;
    f.rows = rows;
    f.cols = cols;
    f.heads = matrix.heads;
    f.head_dim = matrix.head_dim;

    // Diagnostics.
    double mean_abs_d = 0.0, rms_d = 0.0, variance_d = 0.0, range_d = 0.0;
    const long double range_ld = static_cast<long double>(max_v) - static_cast<long double>(min_v);
    if (!to_finite_double(sum_abs / static_cast<long double>(n_elems), mean_abs_d) ||
        !to_finite_double(std::sqrt(sumsq / static_cast<long double>(n_elems)), rms_d) ||
        !to_finite_double(centered_energy / static_cast<long double>(n_elems), variance_d) ||
        !to_finite_double(range_ld, range_d)) {
        return fail_status(reason, KvFeatStatus::RedOverflow);
    }
    f.mean_abs = mean_abs_d;
    f.rms = rms_d;
    f.variance = variance_d;
    f.dynamic_range = range_d;
    f.max_abs = max_abs;

    // Spectral decomposition.
    SpectralOutcome sp = spectral_decompose(y_norm, rows, cols, config);
    if (sp.status != KvFeatStatus::Ok) {
        return fail_status(reason, sp.status);
    }
    spectral_features_from_spectrum(sp.normalized_eigenvalues, config, f);
    f.normalized_eigenvalues = sp.normalized_eigenvalues;
    f.spectral_approximate = sp.approximate;
    f.spectral_method = sp.method;
    out.subspace = std::move(sp.subspace);

    // Value histogram entropy (row-order and positive-scale invariant).
    {
        const uint32_t bins = config.histogram_bins;
        std::vector<uint64_t> counts(bins, 0);
        const long double span = range_ld;
        if (span > 0.0L) {
            for (double x : data) {
                long double t = (static_cast<long double>(x) - static_cast<long double>(min_v)) / span;
                if (t < 0.0L) t = 0.0L;
                if (t > 1.0L) t = 1.0L;
                long long idx = static_cast<long long>(t * static_cast<long double>(bins));
                if (idx < 0) idx = 0;
                if (idx >= static_cast<long long>(bins)) idx = static_cast<long long>(bins) - 1;
                ++counts[static_cast<size_t>(idx)];
            }
        } else {
            counts[0] = static_cast<uint64_t>(n_elems);
        }
        long double h = 0.0L;
        for (uint64_t c : counts) {
            if (c == 0) continue;
            const long double p = static_cast<long double>(c) / static_cast<long double>(n_elems);
            h -= p * std::log(p);
        }
        f.value_entropy = (bins > 1)
                ? clamp01(static_cast<double>(h / std::log(static_cast<long double>(bins))))
                : 0.0;
    }

    // Outlier coordinate ratio (robust |x| MAD).
    {
        std::vector<double> abs_vals(n_elems);
        for (size_t i = 0; i < n_elems; ++i) abs_vals[i] = std::fabs(data[i]);
        const long double thr = robust_upper_threshold(abs_vals, config.outlier_sigma);
        uint64_t outliers = 0;
        for (double v : abs_vals) {
            if (static_cast<long double>(v) > thr) ++outliers;
        }
        f.outlier_coordinate_ratio = clamp01(static_cast<double>(outliers) /
                                             static_cast<double>(n_elems));
    }

    // Outlier channel ratio (robust column-RMS MAD).
    {
        std::vector<double> col_rms(cols, 0.0);
        for (uint32_t j = 0; j < cols; ++j) {
            long double acc = 0.0L;
            for (uint32_t i = 0; i < rows; ++i) {
                const double x = data[static_cast<size_t>(i) * cols + j];
                acc += static_cast<long double>(x) * static_cast<long double>(x);
            }
            double r = 0.0;
            if (!to_finite_double(std::sqrt(acc / static_cast<long double>(rows)), r)) {
                return fail_status(reason, KvFeatStatus::RedOverflow);
            }
            col_rms[j] = r;
        }
        const long double thr = robust_upper_threshold(col_rms, config.outlier_sigma);
        uint64_t outliers = 0;
        for (double v : col_rms) {
            if (static_cast<long double>(v) > thr) ++outliers;
        }
        f.outlier_channel_ratio = clamp01(static_cast<double>(outliers) /
                                          static_cast<double>(cols));
    }

    // Zero / sparsity / dimensionless CV / dynamic range.
    f.zero_ratio = clamp01(static_cast<double>(zero_count) / static_cast<double>(n_elems));
    {
        uint64_t sparse = 0;
        const long double thr = static_cast<long double>(config.sparsity_rel_eps) *
                                static_cast<long double>(max_abs);
        for (double x : data) {
            if (static_cast<long double>(std::fabs(x)) <= thr) ++sparse;
        }
        f.sparsity_ratio = clamp01(static_cast<double>(sparse) / static_cast<double>(n_elems));
    }
    f.dynamic_range_rel = squash_nonneg(range_ld / (static_cast<long double>(rms_d) + kEpsLd));
    f.variance_cv = squash_nonneg(std::sqrt(static_cast<long double>(variance_d)) /
                                   (static_cast<long double>(mean_abs_d) + kEpsLd));

    // Row RMS / row variance statistics.
    std::vector<double> row_rms(rows, 0.0);
    std::vector<double> row_vars(rows, 0.0);
    for (uint32_t i = 0; i < rows; ++i) {
        const double * row = data.data() + static_cast<size_t>(i) * cols;
        long double rsum = 0.0L, rsq = 0.0L;
        for (uint32_t j = 0; j < cols; ++j) {
            rsum += static_cast<long double>(row[j]);
            rsq += static_cast<long double>(row[j]) * static_cast<long double>(row[j]);
        }
        const long double rmean = rsum / static_cast<long double>(cols);
        long double rvar = 0.0L;
        for (uint32_t j = 0; j < cols; ++j) {
            const long double d = static_cast<long double>(row[j]) - rmean;
            rvar += d * d;
        }
        double rms_i = 0.0, var_i = 0.0;
        if (!to_finite_double(std::sqrt(rsq / static_cast<long double>(cols)), rms_i) ||
            !to_finite_double(rvar / static_cast<long double>(cols), var_i)) {
            return fail_status(reason, KvFeatStatus::RedOverflow);
        }
        row_rms[i] = rms_i;
        row_vars[i] = var_i;
    }
    auto cv_of = [&](const std::vector<double> & vals, double & out) -> bool {
        if (vals.empty()) {
            out = 0.0;
            return true;
        }
        long double s = 0.0L, s2 = 0.0L;
        for (double v : vals) {
            s += static_cast<long double>(v);
            s2 += static_cast<long double>(v) * static_cast<long double>(v);
        }
        const long double mean = s / static_cast<long double>(vals.size());
        long double var = s2 / static_cast<long double>(vals.size()) - mean * mean;
        if (var < 0.0L) var = 0.0L;
        const long double sd = std::sqrt(var);
        out = squash_nonneg(sd / (mean + kEpsLd));
        return finite_num(out) != 0;
    };
    if (!cv_of(row_rms, f.token_norm_cv) || !cv_of(row_vars, f.row_variance_cv)) {
        return fail_status(reason, KvFeatStatus::RedOverflow);
    }

    // Optional attention-weight features.
    if (!attention_weights.empty()) {
        f.attention_present = true;
        long double wsum = 0.0L;
        long double rsq_total = 0.0L;
        for (uint32_t i = 0; i < rows; ++i) {
            wsum += static_cast<long double>(attention_weights[i]);
            rsq_total += static_cast<long double>(row_rms[i]) *
                         static_cast<long double>(row_rms[i]);
        }
        long double entropy = 0.0L;
        long double tv = 0.0L;
        long double weighted_sq = 0.0L;
        for (uint32_t i = 0; i < rows; ++i) {
            const long double w = static_cast<long double>(attention_weights[i]) / wsum;
            if (w > 0.0L) entropy -= w * std::log(w);
            const long double row_sq = static_cast<long double>(row_rms[i]) *
                                       static_cast<long double>(row_rms[i]);
            const long double q = (rsq_total > 0.0L) ? row_sq / rsq_total : 0.0L;
            tv += std::fabs(w - q);
            weighted_sq += w * row_sq;
        }
        const long double uniform_sq = (rows > 0) ? rsq_total / static_cast<long double>(rows) : 0.0L;
        const long double wrms = std::sqrt(weighted_sq > 0.0L ? weighted_sq : 0.0L);
        const long double urms = std::sqrt(uniform_sq > 0.0L ? uniform_sq : 0.0L);
        const long double sens = (wrms + urms > 0.0L)
                ? std::fabs(wrms - urms) / (wrms + urms)
                : 0.0L;
        f.attention_sensitivity = clamp01(static_cast<double>(sens));
        f.attention_energy_tv = clamp01(static_cast<double>(0.5L * tv));
        f.attention_entropy = (rows > 1)
                ? clamp01(static_cast<double>(entropy / std::log(static_cast<long double>(rows))))
                : 0.0;
    }

    // Head sharing (optional; bounded work guard).
    bool head_ok = false;
    double head_share = 0.0;
    if (matrix.heads > 1) {
        head_ok = compute_head_sharing(y_norm, rows, cols, matrix.heads, matrix.head_dim, head_share);
        if (head_ok) {
            f.head_sharing_available = true;
            f.head_sharing = clamp01(head_share);
        }
    }

    // Final finite validation of every feature.
    const double all_vals[] = {
        f.effective_rank, f.spectral_entropy, f.participation_ratio, f.stable_rank,
        f.numerical_rank, f.top1_energy, f.top2_energy, f.top4_energy, f.top8_energy,
        f.topk_energy, f.outlier_channel_ratio, f.outlier_coordinate_ratio,
        f.value_entropy, f.variance_cv, f.row_variance_cv, f.dynamic_range_rel,
        f.zero_ratio, f.sparsity_ratio, f.attention_sensitivity, f.attention_energy_tv,
        f.attention_entropy, f.token_norm_cv, f.head_sharing, f.mean_abs, f.rms,
        f.variance, f.dynamic_range, f.max_abs,
    };
    for (double v : all_vals) {
        if (!finite_num(v)) return fail_status(reason, KvFeatStatus::RedOverflow);
    }
    out.features = std::move(f);
    return KvFeatStatus::Ok;
}

// -----------------------------------------------------------------------------
// Canonical JSON building / validation
// -----------------------------------------------------------------------------

bool build_canonical_json(const KvFeatResult & result, std::string & out_json) {
    if (result.status != KvFeatStatus::Ok) return false;
    if (result.reason != "OK") return false;
    if (!label_valid(result.source_label)) return false;
    for (double v : result.feature_vector) {
        if (!finite_num(v) || v < 0.0 || v > 1.0) return false;
    }
    if (!finite_num(result.mean_abs) || !finite_num(result.rms) ||
        !finite_num(result.variance) || !finite_num(result.dynamic_range) ||
        result.mean_abs < 0.0 || result.rms < 0.0 || result.variance < 0.0 ||
        result.dynamic_range < 0.0) {
        return false;
    }
    const bool dbg = false;
    (void)dbg;
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{";
    oss << "\"schema\":\"kvfeat.v1\",";
    oss << "\"schema_version\":" << kKvFeatSchemaVersion << ",";
    oss << "\"execution_class\":\"" << kv_feat_execution_class() << "\",";
    oss << "\"classical_cpu\":true,\"quantum_claim\":false,";
    oss << "\"source_label\":\"" << json_escape(result.source_label) << "\",";
    oss << "\"status\":\"OK\",\"reason\":\"OK\",";
    oss << "\"shape\":{\"layers\":" << result.layers
        << ",\"tokens\":" << result.tokens
        << ",\"heads\":" << result.heads
        << ",\"head_dim\":" << result.head_dim
        << ",\"blocks\":" << result.blocks.size() << "},";
    oss << "\"availability\":{\"attention\":" << (result.attention_available ? "true" : "false")
        << ",\"head_sharing\":" << (result.head_sharing_available ? "true" : "false")
        << ",\"layer_sharing\":" << (result.layer_sharing_available ? "true" : "false")
        << ",\"kv_cross\":" << (result.kv_cross_available ? "true" : "false") << "},";
    oss << "\"feature_count\":" << kKvFeatVectorDim << ",";
    oss << "\"feature_names\":[";
    for (size_t i = 0; i < kKvFeatVectorDim; ++i) {
        if (i) oss << ",";
        oss << "\"" << kv_feat_dim_name(i) << "\"";
    }
    oss << "],";
    oss << "\"features\":[";
    for (size_t i = 0; i < kKvFeatVectorDim; ++i) {
        if (i) oss << ",";
        oss << fmt_double(result.feature_vector[i]);
    }
    oss << "],";
    oss << "\"diagnostics\":{\"mean_abs\":" << fmt_double(result.mean_abs)
        << ",\"rms\":" << fmt_double(result.rms)
        << ",\"variance\":" << fmt_double(result.variance)
        << ",\"dynamic_range\":" << fmt_double(result.dynamic_range)
        << ",\"block_count\":" << result.blocks.size() << "}";
    oss << "}";
    if (!oss.good()) return false;
    out_json = oss.str();
    return out_json.size() <= kKvFeatMaxEnvelopeBytes;
}

// -----------------------------------------------------------------------------
// Capture file byte helpers
// -----------------------------------------------------------------------------

void put_u32_le(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xffu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
}

void put_u64_le(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
}

uint32_t get_u32_le(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t get_u64_le(const uint8_t * p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

void put_f32_le(std::vector<uint8_t> & out, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u32_le(out, bits);
}

float get_f32_le(const uint8_t * p) noexcept {
    const uint32_t bits = get_u32_le(p);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

const uint8_t kCaptureMagic[8] = {'K', 'V', 'F', 'C', 'A', 'P', '1', '\0'};

} // namespace

// -----------------------------------------------------------------------------
// Public status / metadata / hashing
// -----------------------------------------------------------------------------

const char * kv_feat_status_reason(KvFeatStatus status) noexcept {
    switch (status) {
        case KvFeatStatus::Ok: return "OK";
        case KvFeatStatus::NoDataMissing: return "NODATA:missing-input";
        case KvFeatStatus::NoDataEmpty: return "NODATA:empty-input";
        case KvFeatStatus::NoDataNonFinite: return "NODATA:non-finite";
        case KvFeatStatus::NoDataShape: return "NODATA:shape-mismatch";
        case KvFeatStatus::NoDataBounds: return "NODATA:bounds-exceeded";
        case KvFeatStatus::NoDataInvalidConfig: return "NODATA:invalid-config";
        case KvFeatStatus::NoDataInvalidInput: return "NODATA:invalid-input";
        case KvFeatStatus::NoDataInvalidAttention: return "NODATA:invalid-attention";
        case KvFeatStatus::NoDataZeroVariance: return "NODATA:zero-variance";
        case KvFeatStatus::NoDataOverflow: return "NODATA:overflow-guard";
        case KvFeatStatus::NoDataSpectral: return "NODATA:spectral-failed";
        case KvFeatStatus::NoDataInsufficient: return "NODATA:insufficient-data";
        case KvFeatStatus::NoDataIo: return "NODATA:capture-io";
        case KvFeatStatus::NoDataNotObserved: return "NODATA:not-observed";
        case KvFeatStatus::RedMalformedEnvelope: return "RED:malformed-envelope";
        case KvFeatStatus::RedShaMismatch: return "RED:sha-mismatch";
        case KvFeatStatus::RedChecksumMismatch: return "RED:checksum-mismatch";
        case KvFeatStatus::RedBadMagic: return "RED:bad-magic";
        case KvFeatStatus::RedUnsupportedVersion: return "RED:unsupported-version";
        case KvFeatStatus::RedTruncatedCapture: return "RED:truncated-capture";
        case KvFeatStatus::RedTrailingBytes: return "RED:trailing-bytes";
        case KvFeatStatus::RedMalformedCapture: return "RED:malformed-capture";
        case KvFeatStatus::RedOverflow: return "RED:overflow-guard";
        case KvFeatStatus::RedTamperedFeature: return "RED:tampered-feature";
        case KvFeatStatus::RedLengthMismatch: return "RED:length-mismatch";
    }
    return "NODATA:invalid-input";
}

bool kv_feat_status_ok(KvFeatStatus status) noexcept {
    return status == KvFeatStatus::Ok;
}

bool kv_feat_status_is_nodata(KvFeatStatus status) noexcept {
    const int32_t v = static_cast<int32_t>(status);
    return v < 0 && v > -20;
}

bool kv_feat_status_is_red(KvFeatStatus status) noexcept {
    return static_cast<int32_t>(status) <= -20;
}

const char * kv_feat_execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * kv_feat_scope_note() noexcept {
    return "Classical CPU deterministic feature extraction over KV matrices; "
           "no quantum algorithm, speedup or hardware claim. SYNTHETIC/CAPTURED "
           "labels are provenance metadata; latent geometry is a mathematical "
           "index, not physical spacetime.";
}

void kv_feat_sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256_impl(data, len, out);
}

std::string kv_feat_hex_digest(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2] = hex[(digest[i] >> 4) & 0x0fu];
        out[i * 2 + 1] = hex[digest[i] & 0x0fu];
    }
    return out;
}

std::string kv_feat_sha256_hex(const std::string & bytes) {
    uint8_t digest[32];
    sha256_impl(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), digest);
    return kv_feat_hex_digest(digest);
}

uint64_t kv_feat_fnv1a64(const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string kv_feat_fnv1a64_hex(const std::string & bytes) {
    static const char * hex = "0123456789abcdef";
    const uint64_t h = kv_feat_fnv1a64(bytes.data(), bytes.size());
    std::string out(16, '0');
    for (int i = 0; i < 16; ++i) {
        out[static_cast<size_t>(15 - i)] = hex[(h >> (4 * i)) & 0x0fu];
    }
    return out;
}

// -----------------------------------------------------------------------------
// Dimension names
// -----------------------------------------------------------------------------

const char * kv_feat_dim_name(size_t index) noexcept {
    switch (static_cast<KvFeatDim>(index)) {
        case KvFeatDim::EffectiveRank: return "effective_rank";
        case KvFeatDim::SpectralEntropy: return "spectral_entropy";
        case KvFeatDim::ParticipationRatio: return "participation_ratio";
        case KvFeatDim::StableRank: return "stable_rank";
        case KvFeatDim::Top1Energy: return "top1_energy";
        case KvFeatDim::Top2Energy: return "top2_energy";
        case KvFeatDim::Top4Energy: return "top4_energy";
        case KvFeatDim::Top8Energy: return "top8_energy";
        case KvFeatDim::TopKEnergy: return "topk_energy";
        case KvFeatDim::NumericalRank: return "numerical_rank";
        case KvFeatDim::OutlierChannelRatio: return "outlier_channel_ratio";
        case KvFeatDim::OutlierCoordinateRatio: return "outlier_coordinate_ratio";
        case KvFeatDim::ValueEntropy: return "value_entropy";
        case KvFeatDim::VarianceCV: return "variance_cv";
        case KvFeatDim::RowVarianceCV: return "row_variance_cv";
        case KvFeatDim::DynamicRangeRel: return "dynamic_range_rel";
        case KvFeatDim::ZeroRatio: return "zero_ratio";
        case KvFeatDim::SparsityRatio: return "sparsity_ratio";
        case KvFeatDim::AttentionSensitivity: return "attention_sensitivity";
        case KvFeatDim::AttentionEnergyTV: return "attention_energy_tv";
        case KvFeatDim::AttentionEntropy: return "attention_entropy";
        case KvFeatDim::TokenNormCV: return "token_norm_cv";
        case KvFeatDim::HeadSharing: return "head_sharing";
        case KvFeatDim::LayerSharing: return "layer_sharing";
        case KvFeatDim::KvCorrelation: return "kv_correlation";
        case KvFeatDim::KvPrincipalOverlap: return "kv_principal_overlap";
        case KvFeatDim::KvPrincipalAngleMean: return "kv_principal_angle_mean";
        case KvFeatDim::KvGrassmannDistance: return "kv_grassmann_distance";
    }
    return "unknown";
}

const char * kv_feat_dim_name(KvFeatDim dim) noexcept {
    return kv_feat_dim_name(kv_feat_dim_index(dim));
}

size_t kv_feat_dim_index(KvFeatDim dim) noexcept {
    return static_cast<size_t>(dim);
}

const char * kv_feat_stream_name(KvFeatStream stream) noexcept {
    switch (stream) {
        case KvFeatStream::Key: return "K";
        case KvFeatStream::Value: return "V";
    }
    return "?";
}

// -----------------------------------------------------------------------------
// Config / input validation
// -----------------------------------------------------------------------------

bool kv_feat_config_valid(const KvFeatConfig & config,
                          std::string * reason) noexcept {
    auto bad = [&](const char * why) {
        set_reason(reason, why);
        return false;
    };
    if (!label_valid(config.source_label)) return bad("NODATA:invalid-config");
    if (config.top_k < 1 || config.top_k > 16) return bad("NODATA:invalid-config");
    if (config.max_jacobi_dim < 8 || config.max_jacobi_dim > 256) {
        return bad("NODATA:invalid-config");
    }
    if (config.power_iterations < 1 || config.power_iterations > 128) {
        return bad("NODATA:invalid-config");
    }
    if (config.subspace_rank < 1 || config.subspace_rank > 16) {
        return bad("NODATA:invalid-config");
    }
    if (config.histogram_bins < 8 || config.histogram_bins > 256) {
        return bad("NODATA:invalid-config");
    }
    if (!finite_num(config.outlier_sigma) ||
        config.outlier_sigma < 2.0 || config.outlier_sigma > 20.0) {
        return bad("NODATA:invalid-config");
    }
    if (!finite_num(config.numerical_rank_rel) ||
        config.numerical_rank_rel < 1e-12 || config.numerical_rank_rel > 1e-1) {
        return bad("NODATA:invalid-config");
    }
    if (!finite_num(config.sparsity_rel_eps) ||
        config.sparsity_rel_eps < 0.0 || config.sparsity_rel_eps > 1e-2) {
        return bad("NODATA:invalid-config");
    }
    if (config.max_elements < 1 || config.max_elements > kKvFeatHardMaxElements) {
        return bad("NODATA:invalid-config");
    }
    return true;
}

bool kv_feat_matrix_valid(const KvFeatMatrix & matrix,
                          const KvFeatConfig & config,
                          std::string * reason) noexcept {
    uint64_t elems = 0;
    const KvFeatStatus st = validate_matrix_status(matrix, config, elems, reason);
    return st == KvFeatStatus::Ok;
}

bool kv_feat_capture_valid(const KvFeatCapture & capture,
                           const KvFeatConfig & config,
                           std::string * reason) noexcept {
    const KvFeatStatus st = validate_capture_status(capture, config, reason);
    return st == KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_matrix_from_f32(
        const float * data,
        size_t count,
        uint32_t rows,
        uint32_t cols,
        uint32_t heads,
        uint32_t head_dim,
        KvFeatMatrix & out,
        std::string * reason) {
    out = KvFeatMatrix{};
    uint64_t elems = 0;
    KvFeatStatus st = validate_dims(rows, cols, heads, head_dim,
                                    kKvFeatHardMaxElements, elems, reason);
    if (st != KvFeatStatus::Ok) return st;
    if (data == nullptr) return fail_status(reason, KvFeatStatus::NoDataMissing);
    if (count != static_cast<size_t>(elems)) {
        return fail_status(reason, KvFeatStatus::NoDataShape);
    }
    KvFeatMatrix tmp;
    tmp.rows = rows;
    tmp.cols = cols;
    tmp.heads = heads;
    tmp.head_dim = head_dim;
    tmp.data.resize(static_cast<size_t>(elems));
    for (size_t i = 0; i < static_cast<size_t>(elems); ++i) {
        if (!std::isfinite(data[i])) return fail_status(reason, KvFeatStatus::NoDataNonFinite);
        tmp.data[i] = static_cast<double>(data[i]);
    }
    out = std::move(tmp);
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_matrix_from_raw_f32(
        const uint8_t * bytes,
        size_t byte_len,
        uint32_t rows,
        uint32_t cols,
        uint32_t heads,
        uint32_t head_dim,
        KvFeatMatrix & out,
        std::string * reason) {
    out = KvFeatMatrix{};
    uint64_t elems = 0;
    KvFeatStatus st = validate_dims(rows, cols, heads, head_dim,
                                    kKvFeatHardMaxElements, elems, reason);
    if (st != KvFeatStatus::Ok) return st;
    uint64_t need = 0;
    if (!mul_u64(elems, 4u, need)) return fail_status(reason, KvFeatStatus::NoDataOverflow);
    if (bytes == nullptr) return fail_status(reason, KvFeatStatus::NoDataMissing);
    if (byte_len != static_cast<size_t>(need)) {
        return fail_status(reason, KvFeatStatus::NoDataShape);
    }
    KvFeatMatrix tmp;
    tmp.rows = rows;
    tmp.cols = cols;
    tmp.heads = heads;
    tmp.head_dim = head_dim;
    tmp.data.resize(static_cast<size_t>(elems));
    for (size_t i = 0; i < static_cast<size_t>(elems); ++i) {
        const float v = get_f32_le(bytes + i * 4);
        if (!std::isfinite(v)) return fail_status(reason, KvFeatStatus::NoDataNonFinite);
        tmp.data[i] = static_cast<double>(v);
    }
    out = std::move(tmp);
    return KvFeatStatus::Ok;
}

// -----------------------------------------------------------------------------
// Naive baselines
// -----------------------------------------------------------------------------

KvFeatStatus kv_feat_naive_baseline(const KvFeatMatrix & matrix,
                                    KvFeatNaiveBaseline & out,
                                    std::string * reason) {
    out = KvFeatNaiveBaseline{};
    KvFeatConfig cfg;
    cfg.max_elements = kKvFeatHardMaxElements;
    uint64_t elems = 0;
    KvFeatStatus st = validate_matrix_status(matrix, cfg, elems, reason);
    if (st != KvFeatStatus::Ok) return st;
    const uint32_t rows = matrix.rows;
    const uint32_t cols = matrix.cols;
    const size_t n = static_cast<size_t>(elems);
    long double sum_abs = 0.0L, sumsq = 0.0L;
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    uint64_t zeros = 0;
    for (double x : matrix.data) {
        sum_abs += static_cast<long double>(std::fabs(x));
        sumsq += static_cast<long double>(x) * static_cast<long double>(x);
        if (x < min_v) min_v = x;
        if (x > max_v) max_v = x;
        if (x == 0.0) ++zeros;
    }
    double frob = 0.0, mean_abs = 0.0, rms = 0.0, range = 0.0;
    if (!to_finite_double(std::sqrt(sumsq), frob) ||
        !to_finite_double(sum_abs / static_cast<long double>(n), mean_abs) ||
        !to_finite_double(std::sqrt(sumsq / static_cast<long double>(n)), rms) ||
        !to_finite_double(static_cast<long double>(max_v) - static_cast<long double>(min_v), range)) {
        return fail_status(reason, KvFeatStatus::RedOverflow);
    }
    long double mean = 0.0L;
    for (double x : matrix.data) mean += static_cast<long double>(x);
    mean /= static_cast<long double>(n);
    long double var = 0.0L;
    for (double x : matrix.data) {
        const long double d = static_cast<long double>(x) - mean;
        var += d * d;
    }
    double var_d = 0.0;
    if (!to_finite_double(var / static_cast<long double>(n), var_d)) {
        return fail_status(reason, KvFeatStatus::RedOverflow);
    }
    out.frobenius_norm = frob;
    out.raw_mean_abs = mean_abs;
    out.raw_rms = rms;
    out.raw_variance = var_d;
    out.raw_dynamic_range = range;
    out.raw_zero_ratio = clamp01(static_cast<double>(zeros) / static_cast<double>(n));

    std::vector<long double> col_e(cols, 0.0L);
    std::vector<long double> row_e(rows, 0.0L);
    for (uint32_t i = 0; i < rows; ++i) {
        const double * row = matrix.data.data() + static_cast<size_t>(i) * cols;
        for (uint32_t j = 0; j < cols; ++j) {
            const long double sq = static_cast<long double>(row[j]) * static_cast<long double>(row[j]);
            col_e[j] += sq;
            row_e[i] += sq;
        }
    }
    long double col_total = 0.0L, col_max = 0.0L;
    for (long double v : col_e) {
        col_total += v;
        if (v > col_max) col_max = v;
    }
    out.column_energy_share_top1 = (col_total > 0.0L)
            ? clamp01(static_cast<double>(col_max / col_total))
            : 0.0;
    auto raw_cv = [&](const std::vector<long double> & vals, double & out_cv) -> bool {
        if (vals.empty()) return false;
        long double s = 0.0L, s2 = 0.0L;
        for (long double v : vals) {
            s += v;
            s2 += v * v;
        }
        const long double mu = s / static_cast<long double>(vals.size());
        long double variance = s2 / static_cast<long double>(vals.size()) - mu * mu;
        if (variance < 0.0L) variance = 0.0L;
        if (!(mu > 0.0L)) {
            out_cv = 0.0;
            return true;
        }
        return to_finite_double(std::sqrt(variance) / mu, out_cv);
    };
    if (!raw_cv(col_e, out.column_energy_cv) || !raw_cv(row_e, out.row_energy_cv)) {
        return fail_status(reason, KvFeatStatus::RedOverflow);
    }
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_naive_covariance_eigenvalues(
        const KvFeatMatrix & matrix,
        const KvFeatConfig & config,
        std::vector<double> & eigenvalues,
        std::string * reason) {
    eigenvalues.clear();
    uint64_t elems = 0;
    KvFeatStatus st = validate_matrix_status(matrix, config, elems, reason);
    if (st != KvFeatStatus::Ok) return st;
    const uint32_t rows = matrix.rows;
    const uint32_t cols = matrix.cols;
    if (cols > config.max_jacobi_dim) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    std::vector<long double> col_mean(cols, 0.0L);
    for (uint32_t j = 0; j < cols; ++j) {
        long double s = 0.0L;
        for (uint32_t i = 0; i < rows; ++i) {
            s += static_cast<long double>(matrix.data[static_cast<size_t>(i) * cols + j]);
        }
        col_mean[j] = s / static_cast<long double>(rows);
    }
    std::vector<double> y(static_cast<size_t>(elems), 0.0);
    long double centered_energy = 0.0L;
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            const long double d = static_cast<long double>(matrix.data[static_cast<size_t>(i) * cols + j]) -
                                  col_mean[j];
            centered_energy += d * d;
            y[static_cast<size_t>(i) * cols + j] = static_cast<double>(d);
        }
    }
    if (!(centered_energy > 0.0L) || !std::isfinite(centered_energy)) {
        if (!std::isfinite(centered_energy)) {
            return fail_status(reason, KvFeatStatus::RedOverflow);
        }
        return fail_status(reason, KvFeatStatus::NoDataZeroVariance);
    }
    std::vector<double> c(static_cast<size_t>(cols) * cols, 0.0);
    for (uint32_t i = 0; i < rows; ++i) {
        const double * row = y.data() + static_cast<size_t>(i) * cols;
        for (uint32_t a = 0; a < cols; ++a) {
            for (uint32_t b = a; b < cols; ++b) {
                c[static_cast<size_t>(a) * cols + b] += row[a] * row[b];
            }
        }
    }
    for (uint32_t a = 0; a < cols; ++a) {
        for (uint32_t b = 0; b < a; ++b) {
            c[static_cast<size_t>(a) * cols + b] = c[static_cast<size_t>(b) * cols + a];
        }
    }
    EigenResult er = jacobi_eigen(c, cols);
    if (!er.ok) return fail_status(reason, KvFeatStatus::RedOverflow);
    long double total = 0.0L;
    for (uint32_t k = 0; k < cols; ++k) {
        const double lam = er.values[k] > 0.0 ? er.values[k] : 0.0;
        eigenvalues.push_back(lam);
        total += static_cast<long double>(lam);
    }
    if (!(total > 0.0L)) {
        eigenvalues.clear();
        return fail_status(reason, KvFeatStatus::NoDataZeroVariance);
    }
    for (double & v : eigenvalues) {
        v = static_cast<double>(static_cast<long double>(v) / total);
        if (!finite_num(v)) {
            eigenvalues.clear();
            return fail_status(reason, KvFeatStatus::RedOverflow);
        }
    }
    return KvFeatStatus::Ok;
}

// -----------------------------------------------------------------------------
// Extraction
// -----------------------------------------------------------------------------

KvFeatStatus kv_feat_extract_matrix(
        const KvFeatMatrix & matrix,
        const KvFeatConfig & config,
        const std::vector<double> & attention_weights,
        KvFeatResult & out,
        std::string * reason) {
    out = KvFeatResult{};
    BlockInternal bi;
    std::string local_reason;
    KvFeatStatus st = extract_block_internal(matrix, attention_weights, config, 0,
                                             KvFeatStream::Key, bi, &local_reason);
    if (st != KvFeatStatus::Ok) {
        return fail_result(out, st, reason);
    }
    KvFeatResult result;
    result.status = KvFeatStatus::Ok;
    result.reason = "OK";
    result.layers = 1;
    result.tokens = matrix.rows;
    result.heads = matrix.heads;
    result.head_dim = matrix.head_dim;
    result.source_label = config.source_label;
    result.blocks.push_back(bi.features);
    result.attention_available = bi.features.attention_present;
    result.head_sharing_available = bi.features.head_sharing_available;
    result.layer_sharing_available = false;
    result.kv_cross_available = false;
    block_vector_dims(bi.features, result.feature_vector);
    if (result.head_sharing_available) {
        result.feature_vector[static_cast<size_t>(KvFeatDim::HeadSharing)] =
                clamp01(bi.features.head_sharing);
    }
    result.mean_abs = bi.features.mean_abs;
    result.rms = bi.features.rms;
    result.variance = bi.features.variance;
    result.dynamic_range = bi.features.dynamic_range;
    std::string j;
    if (!build_canonical_json(result, j)) {
        return fail_result(out, KvFeatStatus::RedOverflow, reason);
    }
    result.canonical_json = j;
    result.sha256 = kv_feat_sha256_hex(j);
    out = std::move(result);
    if (reason) *reason = "OK";
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_extract_matrix(
        const KvFeatMatrix & matrix,
        const KvFeatConfig & config,
        KvFeatResult & out,
        std::string * reason) {
    static const std::vector<double> kEmpty;
    return kv_feat_extract_matrix(matrix, config, kEmpty, out, reason);
}

KvFeatStatus kv_feat_extract_capture(
        const KvFeatCapture & capture,
        const KvFeatConfig & config,
        KvFeatResult & out,
        std::string * reason) {
    out = KvFeatResult{};
    std::string local_reason;
    KvFeatStatus st = validate_capture_status(capture, config, &local_reason);
    if (st != KvFeatStatus::Ok) return fail_result(out, st, reason);
    if (!label_valid(capture.source_label)) {
        return fail_result(out, KvFeatStatus::NoDataInvalidInput, reason);
    }

    const uint32_t layers = capture.layers;
    const uint32_t cols = capture.heads * capture.head_dim;
    const size_t blocks_n = static_cast<size_t>(layers) * 2u;
    std::vector<BlockInternal> internal(blocks_n);
    std::vector<KvFeatBlockFeatures> blocks;
    blocks.reserve(blocks_n);

    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t s = 0; s < 2u; ++s) {
            const KvFeatStream stream = (s == 0) ? KvFeatStream::Key : KvFeatStream::Value;
            const KvFeatMatrix & m = (s == 0) ? capture.key[l] : capture.value[l];
            static const std::vector<double> kEmpty;
            const std::vector<double> & attn = (capture.attention.empty() ||
                                                capture.attention[l].empty())
                    ? kEmpty
                    : capture.attention[l];
            BlockInternal & bi = internal[static_cast<size_t>(l) * 2u + s];
            st = extract_block_internal(m, attn, config, l, stream, bi, &local_reason);
            if (st != KvFeatStatus::Ok) {
                const std::string rr = local_reason.empty()
                        ? std::string(kv_feat_status_reason(st))
                        : local_reason;
                if (reason) *reason = rr;
                reset_result(out, st, rr);
                return st;
            }
            blocks.push_back(bi.features);
        }
    }

    KvFeatResult result;
    result.status = KvFeatStatus::Ok;
    result.reason = "OK";
    result.layers = layers;
    result.tokens = capture.tokens;
    result.heads = capture.heads;
    result.head_dim = capture.head_dim;
    result.source_label = capture.source_label;
    result.blocks = blocks;

    std::array<double, kKvFeatVectorDim> mean_vec{};
    for (const KvFeatBlockFeatures & b : blocks) {
        std::array<double, kKvFeatVectorDim> bv{};
        block_vector_dims(b, bv);
        for (size_t i = 0; i < static_cast<size_t>(KvFeatDim::HeadSharing); ++i) {
            mean_vec[i] += bv[i];
        }
    }
    for (size_t i = 0; i < static_cast<size_t>(KvFeatDim::HeadSharing); ++i) {
        mean_vec[i] /= static_cast<double>(blocks.size());
    }

    // Head sharing aggregate.
    {
        long double sum = 0.0L;
        uint32_t count = 0;
        for (const KvFeatBlockFeatures & b : blocks) {
            if (b.head_sharing_available) {
                sum += static_cast<long double>(b.head_sharing);
                ++count;
            }
        }
        if (count > 0) {
            result.head_sharing_available = true;
            mean_vec[static_cast<size_t>(KvFeatDim::HeadSharing)] =
                    clamp01(static_cast<double>(sum / static_cast<long double>(count)));
        }
    }

    // K/V subspace principal angles per layer.
    if (layers > 0) {
        long double corr = 0.0L, overlap = 0.0L, angle = 0.0L, grass = 0.0L;
        uint32_t count = 0;
        for (uint32_t l = 0; l < layers; ++l) {
            const BlockInternal & kb = internal[static_cast<size_t>(l) * 2u];
            const BlockInternal & vb = internal[static_cast<size_t>(l) * 2u + 1u];
            PrincipalSummary ps;
            if (!principal_summary(kb.subspace, vb.subspace, ps)) {
                if (reason) *reason = kv_feat_status_reason(KvFeatStatus::NoDataSpectral);
                reset_result(out, KvFeatStatus::NoDataSpectral,
                             kv_feat_status_reason(KvFeatStatus::NoDataSpectral));
                return KvFeatStatus::NoDataSpectral;
            }
            corr += static_cast<long double>(ps.correlation);
            overlap += static_cast<long double>(ps.overlap);
            angle += static_cast<long double>(ps.angle_mean);
            grass += static_cast<long double>(ps.grassmann);
            ++count;
        }
        if (count > 0) {
            result.kv_cross_available = true;
            const long double inv = 1.0L / static_cast<long double>(count);
            mean_vec[static_cast<size_t>(KvFeatDim::KvCorrelation)] =
                    clamp01(static_cast<double>(corr * inv));
            mean_vec[static_cast<size_t>(KvFeatDim::KvPrincipalOverlap)] =
                    clamp01(static_cast<double>(overlap * inv));
            mean_vec[static_cast<size_t>(KvFeatDim::KvPrincipalAngleMean)] =
                    clamp01(static_cast<double>(angle * inv));
            mean_vec[static_cast<size_t>(KvFeatDim::KvGrassmannDistance)] =
                    clamp01(static_cast<double>(grass * inv));
        }
    }

    // Cross-layer subspace overlap (same stream), averaged over stream pairs.
    if (layers >= 2) {
        long double overlap_sum = 0.0L;
        uint32_t count = 0;
        for (uint32_t s = 0; s < 2u; ++s) {
            for (uint32_t l = 0; l < layers; ++l) {
                const BlockInternal & a = internal[static_cast<size_t>(l) * 2u + s];
                for (uint32_t m = l + 1; m < layers; ++m) {
                    const BlockInternal & b = internal[static_cast<size_t>(m) * 2u + s];
                    PrincipalSummary ps;
                    if (!principal_summary(a.subspace, b.subspace, ps)) {
                        if (reason) *reason = kv_feat_status_reason(KvFeatStatus::NoDataSpectral);
                        reset_result(out, KvFeatStatus::NoDataSpectral,
                                     kv_feat_status_reason(KvFeatStatus::NoDataSpectral));
                        return KvFeatStatus::NoDataSpectral;
                    }
                    overlap_sum += static_cast<long double>(ps.overlap);
                    ++count;
                }
            }
        }
        if (count > 0) {
            result.layer_sharing_available = true;
            mean_vec[static_cast<size_t>(KvFeatDim::LayerSharing)] =
                    clamp01(static_cast<double>(overlap_sum / static_cast<long double>(count)));
        }
    }

    result.feature_vector = mean_vec;
    bool any_attention = false;
    bool all_attention = true;
    long double sum_mean_abs = 0.0L, sum_rms = 0.0L, sum_var = 0.0L, sum_range = 0.0L;
    for (const KvFeatBlockFeatures & b : blocks) {
        any_attention = any_attention || b.attention_present;
        all_attention = all_attention && b.attention_present;
        sum_mean_abs += static_cast<long double>(b.mean_abs);
        sum_rms += static_cast<long double>(b.rms);
        sum_var += static_cast<long double>(b.variance);
        sum_range += static_cast<long double>(b.dynamic_range);
    }
    result.attention_available = any_attention && all_attention;
    const long double inv_blocks = 1.0L / static_cast<long double>(blocks.size());
    if (!to_finite_double(sum_mean_abs * inv_blocks, result.mean_abs) ||
        !to_finite_double(sum_rms * inv_blocks, result.rms) ||
        !to_finite_double(sum_var * inv_blocks, result.variance) ||
        !to_finite_double(sum_range * inv_blocks, result.dynamic_range)) {
        return fail_result(out, KvFeatStatus::RedOverflow, reason);
    }
    (void)cols;
    std::string j;
    if (!build_canonical_json(result, j)) {
        return fail_result(out, KvFeatStatus::RedOverflow, reason);
    }
    result.canonical_json = j;
    result.sha256 = kv_feat_sha256_hex(j);
    out = std::move(result);
    if (reason) *reason = "OK";
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_extract_callback(
        const KvFeatCallbackSource & source,
        const KvFeatConfig & config,
        KvFeatResult & out,
        std::string * reason) {
    out = KvFeatResult{};
    std::string local_reason;
    if (!kv_feat_config_valid(config, &local_reason)) {
        return fail_result(out, KvFeatStatus::NoDataInvalidConfig, reason);
    }
    if (!label_valid(source.source_label)) {
        return fail_result(out, KvFeatStatus::NoDataInvalidInput, reason);
    }
    if (source.layers == 0 || source.tokens == 0) {
        return fail_result(out, KvFeatStatus::NoDataEmpty, reason);
    }
    if (source.layers > kKvFeatMaxLayers) {
        return fail_result(out, KvFeatStatus::NoDataBounds, reason);
    }
    if (source.heads == 0 || source.head_dim == 0) {
        return fail_result(out, KvFeatStatus::NoDataShape, reason);
    }
    if (source.heads > kKvFeatMaxHeads || source.head_dim > kKvFeatMaxHeadDim) {
        return fail_result(out, KvFeatStatus::NoDataBounds, reason);
    }
    uint64_t cols_u64 = 0;
    if (!mul_u64(source.heads, source.head_dim, cols_u64) ||
        cols_u64 > kKvFeatMaxCols || cols_u64 > std::numeric_limits<uint32_t>::max()) {
        return fail_result(out, KvFeatStatus::NoDataBounds, reason);
    }
    const uint32_t cols = static_cast<uint32_t>(cols_u64);
    if (source.fill == nullptr) {
        return fail_result(out, KvFeatStatus::NoDataMissing, reason);
    }
    KvFeatCapture capture;
    capture.layers = source.layers;
    capture.tokens = source.tokens;
    capture.heads = source.heads;
    capture.head_dim = source.head_dim;
    capture.source_label = source.source_label;
    capture.key.resize(source.layers);
    capture.value.resize(source.layers);
    for (uint32_t l = 0; l < source.layers; ++l) {
        for (uint32_t s = 0; s < 2u; ++s) {
            const KvFeatStream stream = (s == 0) ? KvFeatStream::Key : KvFeatStream::Value;
            KvFeatMatrix m;
            const KvFeatStatus cst = source.fill(l, stream, m, source.user);
            if (cst != KvFeatStatus::Ok) {
                const std::string rr = kv_feat_status_reason(cst);
                if (reason) *reason = rr;
                reset_result(out, cst, rr);
                return cst;
            }
            if (m.rows != source.tokens || m.cols != cols ||
                m.heads != source.heads || m.head_dim != source.head_dim) {
                return fail_result(out, KvFeatStatus::NoDataShape, reason);
            }
            if (s == 0) capture.key[l] = std::move(m);
            else capture.value[l] = std::move(m);
        }
    }
    return kv_feat_extract_capture(capture, config, out, reason);
}

// -----------------------------------------------------------------------------
// Canonical JSON / receipt / envelope
// -----------------------------------------------------------------------------

std::string kv_feat_canonical_json(const KvFeatResult & result) {
    std::string j;
    if (!build_canonical_json(result, j)) return std::string();
    return j;
}

std::string kv_feat_result_sha256(const KvFeatResult & result) {
    const std::string j = kv_feat_canonical_json(result);
    if (j.empty()) return std::string();
    return kv_feat_sha256_hex(j);
}

KvFeatStatus kv_feat_finalize_receipt(KvFeatResult & result,
                                      std::string * reason) {
    std::string j;
    if (result.status != KvFeatStatus::Ok) {
        const KvFeatStatus st = result.status;
        set_reason(reason, kv_feat_status_reason(st));
        return st;
    }
    if (!label_valid(result.source_label)) {
        return fail_result(result, KvFeatStatus::NoDataInvalidInput, reason);
    }
    if (result.reason != "OK") result.reason = "OK";
    if (!build_canonical_json(result, j)) {
        return fail_result(result, KvFeatStatus::RedOverflow, reason);
    }
    result.canonical_json = j;
    result.sha256 = kv_feat_sha256_hex(j);
    if (reason) *reason = "OK";
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_verify_result_receipt(
        const KvFeatResult & result,
        std::string * reason) {
    if (result.status != KvFeatStatus::Ok) {
        return fail_status(reason, result.status);
    }
    if (result.canonical_json.empty() || result.sha256.empty() ||
        !hex_lower_exact(result.sha256, 64)) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    std::string fresh;
    if (!build_canonical_json(result, fresh)) {
        return fail_status(reason, KvFeatStatus::NoDataInvalidInput);
    }
    if (fresh != result.canonical_json) {
        return fail_status(reason, KvFeatStatus::RedTamperedFeature);
    }
    if (kv_feat_sha256_hex(result.canonical_json) != result.sha256) {
        return fail_status(reason, KvFeatStatus::RedShaMismatch);
    }
    if (reason) *reason = "OK";
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_serialize_receipt(
        const KvFeatResult & result,
        std::string & envelope,
        std::string * reason) {
    envelope.clear();
    std::string local_reason;
    KvFeatStatus st = kv_feat_verify_result_receipt(result, &local_reason);
    if (st != KvFeatStatus::Ok) {
        if (reason) *reason = local_reason.empty()
                ? std::string(kv_feat_status_reason(st)) : local_reason;
        return st;
    }
    const std::string & body = result.canonical_json;
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "KVFEAT1\n";
    oss << "version " << kKvFeatSchemaVersion << "\n";
    oss << "body_len " << body.size() << "\n";
    oss << "checksum " << kv_feat_fnv1a64_hex(body) << "\n";
    oss << "sha256 " << kv_feat_sha256_hex(body) << "\n";
    std::string env = oss.str();
    env += body;
    if (env.size() > kKvFeatMaxEnvelopeBytes) {
        set_reason(reason, kv_feat_status_reason(KvFeatStatus::NoDataBounds));
        return KvFeatStatus::NoDataBounds;
    }
    envelope = std::move(env);
    if (reason) *reason = "OK";
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_verify_receipt_envelope(
        const std::string & envelope,
        std::string * canonical_json,
        std::string * sha256,
        std::string * reason) {
    if (canonical_json) canonical_json->clear();
    if (sha256) sha256->clear();
    if (envelope.empty()) {
        return fail_status(reason, KvFeatStatus::NoDataEmpty);
    }
    if (envelope.size() > kKvFeatMaxEnvelopeBytes) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    auto next_line = [&](size_t & pos, std::string & line) -> bool {
        const size_t nl = envelope.find('\n', pos);
        if (nl == std::string::npos) return false;
        line = envelope.substr(pos, nl - pos);
        pos = nl + 1;
        return true;
    };
    size_t pos = 0;
    std::string line_magic, line_ver, line_len, line_chk, line_sha;
    if (!next_line(pos, line_magic)) return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    if (line_magic != "KVFEAT1") return fail_status(reason, KvFeatStatus::RedBadMagic);
    if (!next_line(pos, line_ver) || !next_line(pos, line_len) ||
        !next_line(pos, line_chk) || !next_line(pos, line_sha)) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    if (line_ver.rfind("version ", 0) != 0) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    uint64_t version = 0;
    if (!parse_u64_dec(line_ver.substr(8), version)) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    if (version != kKvFeatSchemaVersion) {
        return fail_status(reason, KvFeatStatus::RedUnsupportedVersion);
    }
    if (line_len.rfind("body_len ", 0) != 0) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    uint64_t body_len = 0;
    if (!parse_u64_dec(line_len.substr(9), body_len)) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    if (line_chk.rfind("checksum ", 0) != 0) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    const std::string checksum_hex = line_chk.substr(9);
    if (!hex_lower_exact(checksum_hex, 16)) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    if (line_sha.rfind("sha256 ", 0) != 0) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    const std::string sha_hex = line_sha.substr(7);
    if (!hex_lower_exact(sha_hex, 64)) {
        return fail_status(reason, KvFeatStatus::RedMalformedEnvelope);
    }
    if (body_len > static_cast<uint64_t>(envelope.size() - pos)) {
        return fail_status(reason, KvFeatStatus::RedTruncatedCapture);
    }
    if (body_len < static_cast<uint64_t>(envelope.size() - pos)) {
        return fail_status(reason, KvFeatStatus::RedTrailingBytes);
    }
    const std::string body = envelope.substr(pos, static_cast<size_t>(body_len));
    if (kv_feat_fnv1a64_hex(body) != checksum_hex) {
        return fail_status(reason, KvFeatStatus::RedChecksumMismatch);
    }
    const std::string actual_sha = kv_feat_sha256_hex(body);
    if (actual_sha != sha_hex) {
        return fail_status(reason, KvFeatStatus::RedShaMismatch);
    }
    if (canonical_json) *canonical_json = body;
    if (sha256) *sha256 = actual_sha;
    if (reason) *reason = "OK";
    return KvFeatStatus::Ok;
}

// -----------------------------------------------------------------------------
// Capture file serialization / parsing
// -----------------------------------------------------------------------------

KvFeatStatus kv_feat_capture_serialize(
        const KvFeatCapture & capture,
        const KvFeatConfig & config,
        std::vector<uint8_t> & out_bytes,
        std::string * reason) {
    out_bytes.clear();
    std::string local_reason;
    KvFeatStatus st = validate_capture_status(capture, config, &local_reason);
    if (st != KvFeatStatus::Ok) {
        if (reason) *reason = local_reason.empty()
                ? std::string(kv_feat_status_reason(st)) : local_reason;
        return st;
    }
    const bool has_attention = !capture.attention.empty() &&
                               !capture.attention[0].empty();
    const uint64_t cols = static_cast<uint64_t>(capture.heads) * capture.head_dim;
    uint64_t elems_per_block = 0;
    if (!mul_u64(capture.tokens, cols, elems_per_block)) {
        return fail_status(reason, KvFeatStatus::NoDataOverflow);
    }
    uint64_t per_layer_elems = 0;
    if (!mul_u64(elems_per_block, 2u, per_layer_elems)) {
        return fail_status(reason, KvFeatStatus::NoDataOverflow);
    }
    if (has_attention) {
        if (!add_u64(per_layer_elems, capture.tokens, per_layer_elems)) {
            return fail_status(reason, KvFeatStatus::NoDataOverflow);
        }
    }
    uint64_t total_elems = 0;
    if (!mul_u64(per_layer_elems, capture.layers, total_elems)) {
        return fail_status(reason, KvFeatStatus::NoDataOverflow);
    }
    uint64_t payload_bytes = 0;
    if (!mul_u64(total_elems, 4u, payload_bytes)) {
        return fail_status(reason, KvFeatStatus::NoDataOverflow);
    }
    if (payload_bytes > (1ull << 30)) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(payload_bytes));
    for (uint32_t l = 0; l < capture.layers; ++l) {
        for (uint32_t s = 0; s < 2u; ++s) {
            const KvFeatMatrix & m = (s == 0) ? capture.key[l] : capture.value[l];
            for (double x : m.data) {
                const float f = static_cast<float>(x);
                if (!std::isfinite(f)) {
                    return fail_status(reason, KvFeatStatus::RedOverflow);
                }
                put_f32_le(payload, f);
            }
        }
        if (has_attention) {
            for (double w : capture.attention[l]) {
                const float f = static_cast<float>(w);
                if (!std::isfinite(f)) {
                    return fail_status(reason, KvFeatStatus::RedOverflow);
                }
                put_f32_le(payload, f);
            }
        }
    }
    if (payload.size() != payload_bytes) {
        return fail_status(reason, KvFeatStatus::RedOverflow);
    }
    uint8_t digest[32];
    sha256_impl(payload.data(), payload.size(), digest);
    std::vector<uint8_t> out;
    out.reserve(kKvFeatCaptureHeaderBytes + payload.size());
    out.insert(out.end(), kCaptureMagic, kCaptureMagic + 8);
    put_u32_le(out, kKvFeatCaptureVersion);
    put_u32_le(out, capture.layers);
    put_u32_le(out, capture.tokens);
    put_u32_le(out, capture.heads);
    put_u32_le(out, capture.head_dim);
    uint32_t flags = 0;
    if (capture.source_label == "CAPTURED") flags |= 1u;
    if (has_attention) flags |= 2u;
    put_u32_le(out, flags);
    put_u64_le(out, payload_bytes);
    out.insert(out.end(), digest, digest + 32);
    if (out.size() != kKvFeatCaptureHeaderBytes) {
        return fail_status(reason, KvFeatStatus::RedOverflow);
    }
    out.insert(out.end(), payload.begin(), payload.end());
    out_bytes = std::move(out);
    if (reason) *reason = "OK";
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_capture_parse(
        const uint8_t * bytes,
        size_t len,
        const KvFeatConfig & config,
        KvFeatCapture & out,
        std::string * reason) {
    out = KvFeatCapture{};
    std::string local_reason;
    if (!kv_feat_config_valid(config, &local_reason)) {
        return fail_status(reason, KvFeatStatus::NoDataInvalidConfig);
    }
    if (bytes == nullptr) {
        if (len == 0) return fail_status(reason, KvFeatStatus::NoDataEmpty);
        return fail_status(reason, KvFeatStatus::NoDataMissing);
    }
    if (len < 8) return fail_status(reason, KvFeatStatus::RedTruncatedCapture);
    if (std::memcmp(bytes, kCaptureMagic, 8) != 0) {
        return fail_status(reason, KvFeatStatus::RedBadMagic);
    }
    if (len < kKvFeatCaptureHeaderBytes) {
        return fail_status(reason, KvFeatStatus::RedTruncatedCapture);
    }
    const uint32_t version = get_u32_le(bytes + 8);
    if (version != kKvFeatCaptureVersion) {
        return fail_status(reason, KvFeatStatus::RedUnsupportedVersion);
    }
    const uint32_t layers = get_u32_le(bytes + 12);
    const uint32_t tokens = get_u32_le(bytes + 16);
    const uint32_t heads = get_u32_le(bytes + 20);
    const uint32_t head_dim = get_u32_le(bytes + 24);
    const uint32_t flags = get_u32_le(bytes + 28);
    const uint64_t payload_bytes = get_u64_le(bytes + 32);
    if ((flags & ~3u) != 0) {
        return fail_status(reason, KvFeatStatus::RedMalformedCapture);
    }
    const bool has_attention = (flags & 2u) != 0;
    const bool captured = (flags & 1u) != 0;
    if (layers == 0 || tokens == 0) {
        return fail_status(reason, KvFeatStatus::RedMalformedCapture);
    }
    if (layers > kKvFeatMaxLayers || tokens > kKvFeatMaxRows ||
        heads == 0 || head_dim == 0 || heads > kKvFeatMaxHeads ||
        head_dim > kKvFeatMaxHeadDim) {
        if (heads == 0 || head_dim == 0) {
            return fail_status(reason, KvFeatStatus::RedMalformedCapture);
        }
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    uint64_t cols_u64 = 0;
    if (!mul_u64(heads, head_dim, cols_u64) || cols_u64 > kKvFeatMaxCols) {
        return fail_status(reason, KvFeatStatus::RedMalformedCapture);
    }
    const uint32_t cols = static_cast<uint32_t>(cols_u64);
    uint64_t elems_per_block = 0;
    if (!mul_u64(tokens, cols, elems_per_block)) {
        return fail_status(reason, KvFeatStatus::RedMalformedCapture);
    }
    if (elems_per_block > config.max_elements ||
        elems_per_block > kKvFeatHardMaxElements) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    uint64_t per_layer_elems = 0;
    if (!mul_u64(elems_per_block, 2u, per_layer_elems)) {
        return fail_status(reason, KvFeatStatus::RedMalformedCapture);
    }
    if (has_attention) {
        if (!add_u64(per_layer_elems, tokens, per_layer_elems)) {
            return fail_status(reason, KvFeatStatus::RedMalformedCapture);
        }
    }
    uint64_t total_elems = 0;
    if (!mul_u64(per_layer_elems, layers, total_elems) ||
        total_elems > kKvFeatHardMaxTotalElements) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    uint64_t expected_payload = 0;
    if (!mul_u64(total_elems, 4u, expected_payload) ||
        expected_payload != payload_bytes) {
        return fail_status(reason, KvFeatStatus::RedMalformedCapture);
    }
    if (payload_bytes > static_cast<uint64_t>(len - kKvFeatCaptureHeaderBytes)) {
        return fail_status(reason, KvFeatStatus::RedTruncatedCapture);
    }
    if (payload_bytes < static_cast<uint64_t>(len - kKvFeatCaptureHeaderBytes)) {
        return fail_status(reason, KvFeatStatus::RedTrailingBytes);
    }
    const uint8_t * payload = bytes + kKvFeatCaptureHeaderBytes;
    uint8_t digest[32];
    sha256_impl(payload, static_cast<size_t>(payload_bytes), digest);
    if (std::memcmp(digest, bytes + 40, 32) != 0) {
        return fail_status(reason, KvFeatStatus::RedShaMismatch);
    }
    if (payload_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        payload_bytes > (1ull << 30)) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }

    KvFeatCapture cap;
    cap.layers = layers;
    cap.tokens = tokens;
    cap.heads = heads;
    cap.head_dim = head_dim;
    cap.source_label = captured ? "CAPTURED" : "SYNTHETIC";
    cap.key.resize(layers);
    cap.value.resize(layers);
    if (has_attention) cap.attention.resize(layers);
    size_t offset = 0;
    const size_t block_elems = static_cast<size_t>(elems_per_block);
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t s = 0; s < 2u; ++s) {
            KvFeatMatrix m;
            m.rows = tokens;
            m.cols = cols;
            m.heads = heads;
            m.head_dim = head_dim;
            m.data.resize(block_elems);
            for (size_t i = 0; i < block_elems; ++i) {
                const float f = get_f32_le(payload + (offset + i) * 4);
                if (!std::isfinite(f)) {
                    return fail_status(reason, KvFeatStatus::NoDataNonFinite);
                }
                m.data[i] = static_cast<double>(f);
            }
            offset += block_elems;
            if (s == 0) cap.key[l] = std::move(m);
            else cap.value[l] = std::move(m);
        }
        if (has_attention) {
            cap.attention[l].resize(tokens);
            for (uint32_t t = 0; t < tokens; ++t) {
                const float f = get_f32_le(payload + (offset + t) * 4);
                if (!std::isfinite(f)) {
                    return fail_status(reason, KvFeatStatus::NoDataNonFinite);
                }
                cap.attention[l][t] = static_cast<double>(f);
            }
            offset += tokens;
        }
    }
    if (offset * 4u != static_cast<size_t>(payload_bytes)) {
        return fail_status(reason, KvFeatStatus::RedMalformedCapture);
    }
    KvFeatStatus st = validate_capture_status(cap, config, &local_reason);
    if (st != KvFeatStatus::Ok) {
        if (reason) *reason = local_reason.empty()
                ? std::string(kv_feat_status_reason(st)) : local_reason;
        return st;
    }
    out = std::move(cap);
    if (reason) *reason = "OK";
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_capture_write_file(
        const std::string & path,
        const KvFeatCapture & capture,
        const KvFeatConfig & config,
        std::string * reason) {
    std::vector<uint8_t> bytes;
    KvFeatStatus st = kv_feat_capture_serialize(capture, config, bytes, reason);
    if (st != KvFeatStatus::Ok) return st;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return fail_status(reason, KvFeatStatus::NoDataIo);
    ofs.write(reinterpret_cast<const char *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!ofs.good()) return fail_status(reason, KvFeatStatus::NoDataIo);
    ofs.close();
    if (!ofs.good()) return fail_status(reason, KvFeatStatus::NoDataIo);
    if (reason) *reason = "OK";
    return KvFeatStatus::Ok;
}

KvFeatStatus kv_feat_capture_read_file(
        const std::string & path,
        const KvFeatConfig & config,
        KvFeatCapture & out,
        std::string * reason) {
    out = KvFeatCapture{};
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return fail_status(reason, KvFeatStatus::NoDataIo);
    const std::streamoff size_off = ifs.tellg();
    if (size_off < 0) return fail_status(reason, KvFeatStatus::NoDataIo);
    const uint64_t max_file = (1ull << 30) + kKvFeatCaptureHeaderBytes;
    if (static_cast<uint64_t>(size_off) > max_file) {
        return fail_status(reason, KvFeatStatus::NoDataBounds);
    }
    ifs.seekg(0, std::ios::beg);
    if (!ifs) return fail_status(reason, KvFeatStatus::NoDataIo);
    std::vector<uint8_t> bytes(static_cast<size_t>(size_off));
    if (!bytes.empty()) {
        ifs.read(reinterpret_cast<char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
        if (!ifs) return fail_status(reason, KvFeatStatus::NoDataIo);
    }
    return kv_feat_capture_parse(bytes.empty() ? nullptr : bytes.data(), bytes.size(),
                                 config, out, reason);
}

KvFeatStatus kv_feat_extract_capture_file(
        const std::string & path,
        const KvFeatConfig & config,
        KvFeatResult & out,
        std::string * reason) {
    out = KvFeatResult{};
    KvFeatCapture cap;
    std::string local_reason;
    KvFeatStatus st = kv_feat_capture_read_file(path, config, cap, &local_reason);
    if (st != KvFeatStatus::Ok) {
        const std::string rr = local_reason.empty()
                ? std::string(kv_feat_status_reason(st)) : local_reason;
        if (reason) *reason = rr;
        reset_result(out, st, rr);
        return st;
    }
    return kv_feat_extract_capture(cap, config, out, reason);
}

} // namespace kvfeat
} // namespace cyber_llama
