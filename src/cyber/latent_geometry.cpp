// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module latent_geometry; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Classical latent-geometry kernels (Plan 47 / R58, cyber-llama D2 slice).
//
// Deterministic CPU numerical linear algebra with the C++17 standard library
// only. The eigensolver is cyclic Jacobi on the smaller Gram matrix (O(m^3) per
// sweep with a small constant, m = min(n, d) <= kMaxSpectralWorkDim), which is
// exact to machine precision and order-independent. No randomness is used
// anywhere, so identical inputs give bit-identical outputs.
//
// No quantum algorithm, no quantum speedup claim, no physical-dimension claim.

#include "cyber_llama/latent_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace geometry {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTiny = 1e-300;

bool all_finite_f32(const float * a, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(a[i])) {
            return false;
        }
    }
    return true;
}

bool all_finite_f64(const double * a, size_t count) {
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

bool spectral_config_valid(const GeometrySpectralConfig & cfg) {
    if (cfg.top_k < 1u || cfg.top_k > kMaxTopK) {
        return false;
    }
    if (!std::isfinite(cfg.rank_tolerance) || cfg.rank_tolerance < 0.0) {
        return false;
    }
    if (cfg.max_work_dim < 1u || cfg.max_work_dim > kMaxSpectralWorkDim) {
        return false;
    }
    if (cfg.max_jacobi_sweeps < 1u || cfg.max_jacobi_sweeps > 1000u) {
        return false;
    }
    return true;
}

// Validates a row-major n x d float matrix and the work cap on min(n, d).
GeometryStatus validate_matrix(
        const float * data, uint32_t n, uint32_t d, uint32_t max_work_dim) {
    if (data == nullptr) {
        return GeometryStatus::InvalidArgument;
    }
    if (n == 0u || d == 0u) {
        return GeometryStatus::EmptyInput;
    }
    if (static_cast<uint64_t>(n) * static_cast<uint64_t>(d) >
        static_cast<uint64_t>(kMaxGeometryElements)) {
        return GeometryStatus::DimensionTooLarge;
    }
    if (std::min(n, d) > max_work_dim) {
        return GeometryStatus::DimensionTooLarge;
    }
    if (!all_finite_f32(data, static_cast<size_t>(n) * d)) {
        return GeometryStatus::NonFiniteInput;
    }
    return GeometryStatus::Ok;
}

// Optionally returns a centered copy of the matrix (per-column mean removed).
const float * maybe_center(
        const float * data, uint32_t n, uint32_t d, bool center,
        std::vector<float> & storage) {
    if (!center) {
        return data;
    }
    storage.resize(static_cast<size_t>(n) * d);
    std::vector<double> mean(d, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        const float * row = data + static_cast<size_t>(i) * d;
        for (uint32_t j = 0; j < d; ++j) {
            mean[j] += static_cast<double>(row[j]);
        }
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    for (uint32_t j = 0; j < d; ++j) {
        mean[j] *= inv_n;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const float * row = data + static_cast<size_t>(i) * d;
        float * out = storage.data() + static_cast<size_t>(i) * d;
        for (uint32_t j = 0; j < d; ++j) {
            out[j] = static_cast<float>(static_cast<double>(row[j]) - mean[j]);
        }
    }
    return storage.data();
}

// Gram matrix of the smaller dimension: n x n when n <= d, else d x d.
void build_gram(
        const float * src, uint32_t n, uint32_t d,
        std::vector<double> & gram, uint32_t & m) {
    if (n <= d) {
        m = n;
        gram.assign(static_cast<size_t>(n) * n, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            const float * ri = src + static_cast<size_t>(i) * d;
            for (uint32_t j = i; j < n; ++j) {
                const float * rj = src + static_cast<size_t>(j) * d;
                double s = 0.0;
                for (uint32_t k = 0; k < d; ++k) {
                    s += static_cast<double>(ri[k]) * static_cast<double>(rj[k]);
                }
                gram[static_cast<size_t>(i) * n + j] = s;
                gram[static_cast<size_t>(j) * n + i] = s;
            }
        }
    } else {
        m = d;
        gram.assign(static_cast<size_t>(d) * d, 0.0);
        for (uint32_t i = 0; i < d; ++i) {
            for (uint32_t j = i; j < d; ++j) {
                double s = 0.0;
                for (uint32_t r = 0; r < n; ++r) {
                    const float * row = src + static_cast<size_t>(r) * d;
                    s += static_cast<double>(row[i]) * static_cast<double>(row[j]);
                }
                gram[static_cast<size_t>(i) * d + j] = s;
                gram[static_cast<size_t>(j) * d + i] = s;
            }
        }
    }
}

// Cyclic Jacobi eigensolver for a symmetric m x m matrix (row-major, destroyed).
// evecs is m x m with eigenvectors in columns. Returns false if not converged.
bool jacobi_eigen(
        std::vector<double> & a, uint32_t m, uint32_t max_sweeps,
        std::vector<double> & evals, std::vector<double> & evecs) {
    evecs.assign(static_cast<size_t>(m) * m, 0.0);
    for (uint32_t i = 0; i < m; ++i) {
        evecs[static_cast<size_t>(i) * m + i] = 1.0;
    }
    if (m == 0u) {
        evals.clear();
        return false;
    }
    double frob = 0.0;
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < m; ++j) {
            const double v = a[static_cast<size_t>(i) * m + j];
            frob += v * v;
        }
    }
    if (frob <= 0.0) {
        evals.assign(m, 0.0);
        return true;
    }

    for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (uint32_t p = 0; p < m; ++p) {
            for (uint32_t q = p + 1; q < m; ++q) {
                const double v = a[static_cast<size_t>(p) * m + q];
                off += v * v;
            }
        }
        if (off <= 1e-30 * frob) {
            break;
        }
        for (uint32_t p = 0; p < m; ++p) {
            for (uint32_t q = p + 1; q < m; ++q) {
                const double apq = a[static_cast<size_t>(p) * m + q];
                if (std::fabs(apq) <= kTiny) {
                    continue;
                }
                const double app = a[static_cast<size_t>(p) * m + p];
                const double aqq = a[static_cast<size_t>(q) * m + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double abs_theta = std::fabs(theta);
                const double sign = (theta >= 0.0) ? 1.0 : -1.0;
                const double t = sign / (abs_theta + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;

                for (uint32_t i = 0; i < m; ++i) {
                    if (i == p || i == q) {
                        continue;
                    }
                    const double aip = a[static_cast<size_t>(i) * m + p];
                    const double aiq = a[static_cast<size_t>(i) * m + q];
                    const double np = c * aip - s * aiq;
                    const double nq = s * aip + c * aiq;
                    a[static_cast<size_t>(i) * m + p] = np;
                    a[static_cast<size_t>(p) * m + i] = np;
                    a[static_cast<size_t>(i) * m + q] = nq;
                    a[static_cast<size_t>(q) * m + i] = nq;
                }
                a[static_cast<size_t>(p) * m + p] =
                        c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[static_cast<size_t>(q) * m + q] =
                        s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[static_cast<size_t>(p) * m + q] = 0.0;
                a[static_cast<size_t>(q) * m + p] = 0.0;

                for (uint32_t i = 0; i < m; ++i) {
                    const double vip = evecs[static_cast<size_t>(i) * m + p];
                    const double viq = evecs[static_cast<size_t>(i) * m + q];
                    evecs[static_cast<size_t>(i) * m + p] = c * vip - s * viq;
                    evecs[static_cast<size_t>(i) * m + q] = s * vip + c * viq;
                }
            }
        }
    }

    double off = 0.0;
    for (uint32_t p = 0; p < m; ++p) {
        for (uint32_t q = p + 1; q < m; ++q) {
            const double v = a[static_cast<size_t>(p) * m + q];
            off += v * v;
        }
    }
    if (off > 1e-20 * frob) {
        return false;
    }
    evals.resize(m);
    for (uint32_t i = 0; i < m; ++i) {
        evals[i] = a[static_cast<size_t>(i) * m + i];
    }
    return true;
}

// Deterministic descending sort with an index tie-break; reorders eigenvector
// columns together with their eigenvalues.
void sort_eigen_desc(
        std::vector<double> & evals, std::vector<double> & evecs, uint32_t m) {
    std::vector<uint32_t> order(m);
    for (uint32_t i = 0; i < m; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](uint32_t lhs, uint32_t rhs) {
        if (evals[lhs] != evals[rhs]) {
            return evals[lhs] > evals[rhs];
        }
        return lhs < rhs;
    });
    std::vector<double> vals(m);
    std::vector<double> vecs(static_cast<size_t>(m) * m, 0.0);
    for (uint32_t c = 0; c < m; ++c) {
        const uint32_t src = order[c];
        vals[c] = evals[src];
        for (uint32_t r = 0; r < m; ++r) {
            vecs[static_cast<size_t>(r) * m + c] =
                    evecs[static_cast<size_t>(r) * m + src];
        }
    }
    evals.swap(vals);
    evecs.swap(vecs);
}

// Shared spectral accounting. Eigenvalues may be slightly negative from
// roundoff; significantly negative values fail closed as Degenerate.
GeometryStatus summarize_evals(
        std::vector<double> evals, uint32_t ambient, uint32_t n_samples,
        bool centered, uint32_t top_k, double rank_tol,
        GeometrySpectralSummary & out) {
    out = GeometrySpectralSummary{};
    if (evals.empty()) {
        return GeometryStatus::EmptyInput;
    }
    std::sort(evals.begin(), evals.end(), std::greater<double>());
    double max_abs = 0.0;
    for (double v : evals) {
        if (!std::isfinite(v)) {
            return GeometryStatus::NonFiniteInput;
        }
        max_abs = std::max(max_abs, std::fabs(v));
    }
    const double neg_tol = 1e-8 * std::max(1.0, max_abs);
    for (double & v : evals) {
        if (v < 0.0) {
            if (v < -neg_tol) {
                return GeometryStatus::Degenerate;
            }
            v = 0.0;
        }
    }
    double sum = 0.0;
    double sumsq = 0.0;
    for (double v : evals) {
        sum += v;
        sumsq += v * v;
    }
    const double lmax = evals[0];
    out.total_energy = sum;
    out.max_singular_value = std::sqrt(std::max(0.0, lmax));
    out.stable_rank = (lmax > 0.0) ? sum / lmax : 0.0;
    out.participation_ratio = (sumsq > 0.0) ? (sum * sum) / sumsq : 0.0;
    if (sum > 0.0) {
        double entropy = 0.0;
        for (double v : evals) {
            if (v > 0.0) {
                const double p = v / sum;
                entropy -= p * std::log(p);
            }
        }
        out.effective_rank = std::exp(entropy);
    }
    const double rank_threshold = rank_tol * rank_tol * lmax;
    uint32_t rank = 0;
    double explained = 0.0;
    for (double v : evals) {
        if (v > rank_threshold) {
            ++rank;
            explained += v;
        }
    }
    out.rank = rank;
    out.explained_energy = (sum > 0.0) ? explained / sum : 0.0;
    const uint32_t tk = std::min(top_k, static_cast<uint32_t>(evals.size()));
    out.top_energy_fractions.resize(tk);
    for (uint32_t i = 0; i < tk; ++i) {
        out.top_energy_fractions[i] = (sum > 0.0) ? evals[i] / sum : 0.0;
    }
    out.ambient_dim = ambient;
    out.n_samples = n_samples;
    out.centered = centered;
    return GeometryStatus::Ok;
}

// Runs Jacobi on a symmetric matrix and summarizes its spectrum.
GeometryStatus summary_from_symmetric(
        std::vector<double> matrix, uint32_t m, uint32_t ambient, uint32_t n_samples,
        bool centered, uint32_t top_k, double rank_tol, uint32_t max_sweeps,
        GeometrySpectralSummary & out) {
    std::vector<double> evals;
    std::vector<double> evecs;
    if (!jacobi_eigen(matrix, m, max_sweeps, evals, evecs)) {
        out = GeometrySpectralSummary{};
        return GeometryStatus::Degenerate;
    }
    return summarize_evals(evals, ambient, n_samples, centered, top_k, rank_tol, out);
}

// Modified Gram-Schmidt. Returns the number of independent rows (the matrix is
// orthonormalized in place; dependent rows become zero).
uint32_t orthonormalize_rows(
        std::vector<double> & rows, uint32_t count, uint32_t dims) {
    uint32_t kept = 0;
    for (uint32_t i = 0; i < count; ++i) {
        double * ri = rows.data() + static_cast<size_t>(i) * dims;
        double initial = 0.0;
        for (uint32_t j = 0; j < dims; ++j) {
            initial += ri[j] * ri[j];
        }
        initial = std::sqrt(initial);
        if (initial <= 1e-30) {
            continue;
        }
        for (uint32_t p = 0; p < kept; ++p) {
            const double * rp = rows.data() + static_cast<size_t>(p) * dims;
            double dot = 0.0;
            for (uint32_t j = 0; j < dims; ++j) {
                dot += ri[j] * rp[j];
            }
            for (uint32_t j = 0; j < dims; ++j) {
                ri[j] -= dot * rp[j];
            }
        }
        double nrm = 0.0;
        for (uint32_t j = 0; j < dims; ++j) {
            nrm += ri[j] * ri[j];
        }
        nrm = std::sqrt(nrm);
        if (nrm <= 1e-10 * initial) {
            continue;
        }
        for (uint32_t j = 0; j < dims; ++j) {
            ri[j] /= nrm;
        }
        if (kept != i) {
            double * rk = rows.data() + static_cast<size_t>(kept) * dims;
            for (uint32_t j = 0; j < dims; ++j) {
                rk[j] = ri[j];
                ri[j] = 0.0;
            }
        }
        ++kept;
    }
    return kept;
}

// Top-k right singular directions of an n x d matrix.
GeometryStatus top_right_directions(
        const float * data, uint32_t n, uint32_t d, uint32_t k, bool center,
        uint32_t max_work_dim, uint32_t max_sweeps,
        std::vector<float> & out, uint32_t & out_count) {
    out.clear();
    out_count = 0;
    if (k == 0u || k > kMaxTopK) {
        return GeometryStatus::InvalidArgument;
    }
    GeometryStatus st = validate_matrix(data, n, d, max_work_dim);
    if (st != GeometryStatus::Ok) {
        return st;
    }
    std::vector<float> centered;
    const float * src = maybe_center(data, n, d, center, centered);
    std::vector<double> gram;
    uint32_t m = 0;
    build_gram(src, n, d, gram, m);
    std::vector<double> evals;
    std::vector<double> evecs;
    if (!jacobi_eigen(gram, m, max_sweeps, evals, evecs)) {
        return GeometryStatus::Degenerate;
    }
    sort_eigen_desc(evals, evecs, m);
    const double lmax = evals.empty() ? 0.0 : evals[0];
    if (lmax <= 0.0) {
        return GeometryStatus::Degenerate;
    }
    const double threshold = 1e-12 * lmax;
    std::vector<double> dirs;
    uint32_t found = 0;
    const uint32_t take = std::min(k, m);
    for (uint32_t c = 0; c < take; ++c) {
        if (evals[c] <= threshold) {
            break;
        }
        const double sigma = std::sqrt(evals[c]);
        std::vector<double> u(d, 0.0);
        if (n <= d) {
            for (uint32_t i = 0; i < n; ++i) {
                const double vi = evecs[static_cast<size_t>(i) * m + c];
                const float * row = src + static_cast<size_t>(i) * d;
                for (uint32_t j = 0; j < d; ++j) {
                    u[j] += static_cast<double>(row[j]) * vi;
                }
            }
            for (uint32_t j = 0; j < d; ++j) {
                u[j] /= sigma;
            }
        } else {
            for (uint32_t j = 0; j < d; ++j) {
                u[j] = evecs[static_cast<size_t>(j) * m + c];
            }
        }
        for (uint32_t p = 0; p < found; ++p) {
            const double * rp = dirs.data() + static_cast<size_t>(p) * d;
            double dot = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                dot += u[j] * rp[j];
            }
            for (uint32_t j = 0; j < d; ++j) {
                u[j] -= dot * rp[j];
            }
        }
        double nrm = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            nrm += u[j] * u[j];
        }
        nrm = std::sqrt(nrm);
        if (nrm <= 1e-10) {
            continue;
        }
        for (uint32_t j = 0; j < d; ++j) {
            u[j] /= nrm;
        }
        dirs.insert(dirs.end(), u.begin(), u.end());
        ++found;
    }
    if (found == 0u) {
        return GeometryStatus::Degenerate;
    }
    out.assign(dirs.begin(), dirs.end());
    out_count = found;
    return GeometryStatus::Ok;
}

// k x k matrix product C = A * B (row-major).
std::vector<double> matmul(
        const std::vector<double> & a, const std::vector<double> & b, uint32_t k) {
    std::vector<double> c(static_cast<size_t>(k) * k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            double s = 0.0;
            for (uint32_t l = 0; l < k; ++l) {
                s += a[static_cast<size_t>(i) * k + l] *
                     b[static_cast<size_t>(l) * k + j];
            }
            c[static_cast<size_t>(i) * k + j] = s;
        }
    }
    return c;
}

// Square SVD M = U S V^T via the symmetric eigendecomposition of M^T M.
bool svd_square(
        const std::vector<double> & m, uint32_t k,
        std::vector<double> & u, std::vector<double> & s, std::vector<double> & v) {
    std::vector<double> n(static_cast<size_t>(k) * k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            double acc = 0.0;
            for (uint32_t l = 0; l < k; ++l) {
                acc += m[static_cast<size_t>(l) * k + i] *
                       m[static_cast<size_t>(l) * k + j];
            }
            n[static_cast<size_t>(i) * k + j] = acc;
        }
    }
    std::vector<double> evals;
    std::vector<double> evecs;
    if (!jacobi_eigen(n, k, 50u, evals, evecs)) {
        return false;
    }
    sort_eigen_desc(evals, evecs, k);
    s.assign(k, 0.0);
    v = evecs;
    for (uint32_t c = 0; c < k; ++c) {
        s[c] = std::sqrt(std::max(0.0, evals[c]));
    }
    u.assign(static_cast<size_t>(k) * k, 0.0);
    std::vector<bool> have(k, false);
    const double tol = (k > 0u && s[0] > 0.0) ? 1e-12 * s[0] : 0.0;
    for (uint32_t c = 0; c < k; ++c) {
        if (s[c] <= tol) {
            continue;
        }
        for (uint32_t i = 0; i < k; ++i) {
            double acc = 0.0;
            for (uint32_t l = 0; l < k; ++l) {
                acc += m[static_cast<size_t>(i) * k + l] *
                       v[static_cast<size_t>(l) * k + c];
            }
            u[static_cast<size_t>(i) * k + c] = acc / s[c];
        }
        have[c] = true;
    }
    // Complete the orthonormal U for zero singular values.
    for (uint32_t c = 0; c < k; ++c) {
        if (have[c]) {
            continue;
        }
        for (uint32_t cand = 0; cand < k; ++cand) {
            std::vector<double> e(k, 0.0);
            e[cand] = 1.0;
            for (uint32_t p = 0; p < k; ++p) {
                if (!have[p]) {
                    continue;
                }
                double dot = 0.0;
                for (uint32_t i = 0; i < k; ++i) {
                    dot += e[i] * u[static_cast<size_t>(i) * k + p];
                }
                for (uint32_t i = 0; i < k; ++i) {
                    e[i] -= dot * u[static_cast<size_t>(i) * k + p];
                }
            }
            double nrm = 0.0;
            for (double val : e) {
                nrm += val * val;
            }
            nrm = std::sqrt(nrm);
            if (nrm > 1e-8) {
                for (uint32_t i = 0; i < k; ++i) {
                    u[static_cast<size_t>(i) * k + c] = e[i] / nrm;
                }
                have[c] = true;
                break;
            }
        }
    }
    return true;
}

double rotation_angle(const std::vector<double> & r, uint32_t k) {
    if (k == 0u) {
        return 0.0;
    }
    if (k == 1u) {
        return (r[0] >= 0.0) ? 0.0 : kPi;
    }
    double trace = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        trace += r[static_cast<size_t>(i) * k + i];
    }
    double cos_theta = (trace - static_cast<double>(k - 2u)) / 2.0;
    cos_theta = std::max(-1.0, std::min(1.0, cos_theta));
    return std::acos(cos_theta);
}

} // namespace

// -----------------------------------------------------------------------------
// Status strings
// -----------------------------------------------------------------------------

const char * geometry_status_reason(GeometryStatus status) {
    switch (status) {
        case GeometryStatus::Ok:                return "OK";
        case GeometryStatus::InvalidArgument:   return "NODATA:invalid-argument";
        case GeometryStatus::NonFiniteInput:     return "NODATA:non-finite-input";
        case GeometryStatus::EmptyInput:         return "NODATA:empty-input";
        case GeometryStatus::Degenerate:         return "NODATA:degenerate";
        case GeometryStatus::RankUnachievable:   return "NODATA:rank-unachievable";
        case GeometryStatus::DimensionTooLarge:  return "NODATA:dimension-too-large";
        case GeometryStatus::Disabled:            return "NODATA:geometry-wiring-disabled";
    }
    return "NODATA:unknown-status";
}

const char * geometry_execution_class() {
    return "CLASSICAL-NUMERICAL-LA:jacobi-gram";
}

const char * retrieval_control_name(RetrievalControl control) {
    switch (control) {
        case RetrievalControl::None:         return "none";
        case RetrievalControl::ShuffleBasis: return "shuffle-basis";
        case RetrievalControl::NoInfo:       return "no-info";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// 1. Spectral summary
// -----------------------------------------------------------------------------

GeometryStatus spectral_summary(
        const float * data, uint32_t n, uint32_t d,
        const GeometrySpectralConfig & cfg, GeometrySpectralSummary & out) {
    out = GeometrySpectralSummary{};
    if (!spectral_config_valid(cfg)) {
        return GeometryStatus::InvalidArgument;
    }
    const GeometryStatus st = validate_matrix(data, n, d, cfg.max_work_dim);
    if (st != GeometryStatus::Ok) {
        return st;
    }
    std::vector<float> centered;
    const float * src = maybe_center(data, n, d, cfg.center, centered);
    std::vector<double> gram;
    uint32_t m = 0;
    build_gram(src, n, d, gram, m);
    std::vector<double> evals;
    std::vector<double> evecs;
    if (!jacobi_eigen(gram, m, cfg.max_jacobi_sweeps, evals, evecs)) {
        return GeometryStatus::Degenerate;
    }
    return summarize_evals(evals, d, n, cfg.center, cfg.top_k,
                           cfg.rank_tolerance, out);
}

// -----------------------------------------------------------------------------
// 2. Streaming geometry tracker
// -----------------------------------------------------------------------------

namespace {

GeometryStatus tracker_config_status(const GeometryTrackerConfig & cfg) {
    if (cfg.max_samples < 1u || cfg.max_samples > kMaxTrackerSamples) {
        return GeometryStatus::InvalidArgument;
    }
    if (cfg.max_dims < 1u || cfg.max_dims > kMaxTrackerDims) {
        return GeometryStatus::InvalidArgument;
    }
    if (cfg.top_k < 1u || cfg.top_k > kMaxTopK) {
        return GeometryStatus::InvalidArgument;
    }
    if (!std::isfinite(cfg.ema_decay) || cfg.ema_decay < 0.0 || cfg.ema_decay >= 1.0) {
        return GeometryStatus::InvalidArgument;
    }
    return GeometryStatus::Ok;
}

} // namespace

GeometryTracker::GeometryTracker() : GeometryTracker(GeometryTrackerConfig{}) {}

GeometryTracker::GeometryTracker(const GeometryTrackerConfig & config)
        : cfg_(config), cfg_status_(tracker_config_status(config)) {
    if (cfg_status_ == GeometryStatus::Ok) {
        ring_.reserve(cfg_.max_samples);
    }
}

GeometryStatus GeometryTracker::add_row(const float * row, uint32_t dims) {
    if (cfg_status_ != GeometryStatus::Ok) {
        return cfg_status_;
    }
    if (row == nullptr) {
        return GeometryStatus::InvalidArgument;
    }
    if (dims == 0u) {
        return GeometryStatus::EmptyInput;
    }
    if (dims > cfg_.max_dims) {
        return GeometryStatus::DimensionTooLarge;
    }
    if (dims_ != 0u && dims != dims_) {
        return GeometryStatus::InvalidArgument;
    }
    if (!all_finite_f32(row, dims)) {
        return GeometryStatus::NonFiniteInput;
    }
    if (dims_ == 0u) {
        dims_ = dims;
        if (cfg_.ema_sketch) {
            ema_mean_.assign(dims, 0.0);
            ema_gram_.assign(static_cast<size_t>(dims) * dims, 0.0);
        }
    }

    if (ring_.size() < cfg_.max_samples) {
        ring_.emplace_back(row, row + dims);
    } else {
        ring_[ring_pos_].assign(row, row + dims);
        ring_pos_ = (ring_pos_ + 1u) % cfg_.max_samples;
    }
    stored_ = static_cast<uint32_t>(ring_.size());
    ++rows_seen_;

    if (cfg_.ema_sketch) {
        if (!ema_started_) {
            for (uint32_t j = 0; j < dims; ++j) {
                ema_mean_[j] = static_cast<double>(row[j]);
            }
            for (uint32_t j = 0; j < dims; ++j) {
                for (uint32_t l = 0; l < dims; ++l) {
                    ema_gram_[static_cast<size_t>(j) * dims + l] =
                            static_cast<double>(row[j]) * static_cast<double>(row[l]);
                }
            }
            ema_started_ = true;
        } else {
            const double w = cfg_.ema_decay;
            const double one_minus_w = 1.0 - w;
            for (uint32_t j = 0; j < dims; ++j) {
                ema_mean_[j] = w * ema_mean_[j] +
                        one_minus_w * static_cast<double>(row[j]);
            }
            for (uint32_t j = 0; j < dims; ++j) {
                for (uint32_t l = 0; l < dims; ++l) {
                    ema_gram_[static_cast<size_t>(j) * dims + l] =
                            w * ema_gram_[static_cast<size_t>(j) * dims + l] +
                            one_minus_w * static_cast<double>(row[j]) *
                                    static_cast<double>(row[l]);
                }
            }
        }
    }
    return GeometryStatus::Ok;
}

void GeometryTracker::reset() {
    ring_.clear();
    ring_pos_ = 0;
    stored_ = 0;
    dims_ = 0;
    rows_seen_ = 0;
    ema_started_ = false;
    ema_mean_.clear();
    ema_gram_.clear();
}

uint64_t GeometryTracker::memory_bytes() const {
    uint64_t bytes = static_cast<uint64_t>(ring_.size()) * dims_ * sizeof(float);
    bytes += static_cast<uint64_t>(ema_mean_.size()) * sizeof(double);
    bytes += static_cast<uint64_t>(ema_gram_.size()) * sizeof(double);
    return bytes;
}

GeometryStatus GeometryTracker::summary(GeometrySpectralSummary & out) const {
    out = GeometrySpectralSummary{};
    if (cfg_status_ != GeometryStatus::Ok) {
        return cfg_status_;
    }
    if (stored_ == 0u) {
        return GeometryStatus::EmptyInput;
    }
    std::vector<float> buffer;
    buffer.reserve(static_cast<size_t>(stored_) * dims_);
    for (uint32_t i = 0; i < stored_; ++i) {
        const uint32_t idx = (ring_.size() < cfg_.max_samples)
                ? i
                : static_cast<uint32_t>(
                        (ring_pos_ + i) % cfg_.max_samples);
        buffer.insert(buffer.end(), ring_[idx].begin(), ring_[idx].end());
    }
    GeometrySpectralConfig cfg;
    cfg.center = cfg_.center;
    cfg.top_k = cfg_.top_k;
    cfg.max_work_dim = std::min(cfg_.max_dims, kMaxSpectralWorkDim);
    return spectral_summary(buffer.data(), stored_, dims_, cfg, out);
}

GeometryStatus GeometryTracker::sketch_summary(GeometrySpectralSummary & out) const {
    out = GeometrySpectralSummary{};
    if (cfg_status_ != GeometryStatus::Ok) {
        return cfg_status_;
    }
    if (!cfg_.ema_sketch || !ema_started_) {
        return GeometryStatus::EmptyInput;
    }
    const uint32_t dims = dims_;
    std::vector<double> cov(static_cast<size_t>(dims) * dims, 0.0);
    for (uint32_t i = 0; i < dims; ++i) {
        for (uint32_t j = 0; j < dims; ++j) {
            double val = ema_gram_[static_cast<size_t>(i) * dims + j];
            if (cfg_.center) {
                val -= ema_mean_[i] * ema_mean_[j];
            }
            cov[static_cast<size_t>(i) * dims + j] = val;
        }
    }
    return summary_from_symmetric(
            cov, dims, dims,
            static_cast<uint32_t>(std::min<uint64_t>(rows_seen_, 0xFFFFFFFFULL)),
            cfg_.center, cfg_.top_k, 1e-6, 50u, out);
}

GeometryStatus GeometryTracker::basis(uint32_t k, std::vector<float> & out) const {
    out.clear();
    if (cfg_status_ != GeometryStatus::Ok) {
        return cfg_status_;
    }
    if (stored_ == 0u) {
        return GeometryStatus::EmptyInput;
    }
    std::vector<float> buffer;
    buffer.reserve(static_cast<size_t>(stored_) * dims_);
    for (uint32_t i = 0; i < stored_; ++i) {
        const uint32_t idx = (ring_.size() < cfg_.max_samples)
                ? i
                : static_cast<uint32_t>(
                        (ring_pos_ + i) % cfg_.max_samples);
        buffer.insert(buffer.end(), ring_[idx].begin(), ring_[idx].end());
    }
    uint32_t found = 0;
    return top_right_directions(
            buffer.data(), stored_, dims_, k, cfg_.center,
            std::min(cfg_.max_dims, kMaxSpectralWorkDim), 50u, out, found);
}

// -----------------------------------------------------------------------------
// 3. Principal angles / Grassmann geometry
// -----------------------------------------------------------------------------

GeometryStatus principal_angles(
        const float * a, uint32_t a_count,
        const float * b, uint32_t b_count,
        uint32_t dims, bool orthonormalize, PrincipalAngles & out) {
    out = PrincipalAngles{};
    if (a == nullptr || b == nullptr || dims == 0u ||
        a_count == 0u || b_count == 0u ||
        a_count > kMaxTopK || b_count > kMaxTopK) {
        return GeometryStatus::InvalidArgument;
    }
    if ((static_cast<uint64_t>(a_count) + b_count) * dims >
        static_cast<uint64_t>(kMaxGeometryElements)) {
        return GeometryStatus::DimensionTooLarge;
    }
    if (!all_finite_f32(a, static_cast<size_t>(a_count) * dims) ||
        !all_finite_f32(b, static_cast<size_t>(b_count) * dims)) {
        return GeometryStatus::NonFiniteInput;
    }
    std::vector<double> aa(static_cast<size_t>(a_count) * dims);
    std::vector<double> bb(static_cast<size_t>(b_count) * dims);
    for (size_t i = 0; i < aa.size(); ++i) {
        aa[i] = static_cast<double>(a[i]);
    }
    for (size_t i = 0; i < bb.size(); ++i) {
        bb[i] = static_cast<double>(b[i]);
    }
    if (orthonormalize) {
        if (orthonormalize_rows(aa, a_count, dims) != a_count ||
            orthonormalize_rows(bb, b_count, dims) != b_count) {
            return GeometryStatus::Degenerate;
        }
    }

    // M = A B^T (a_count x b_count), then N = M^T M (b_count x b_count).
    std::vector<double> mm(static_cast<size_t>(a_count) * b_count, 0.0);
    for (uint32_t i = 0; i < a_count; ++i) {
        for (uint32_t j = 0; j < b_count; ++j) {
            double acc = 0.0;
            for (uint32_t l = 0; l < dims; ++l) {
                acc += aa[static_cast<size_t>(i) * dims + l] *
                       bb[static_cast<size_t>(j) * dims + l];
            }
            mm[static_cast<size_t>(i) * b_count + j] = acc;
        }
    }
    std::vector<double> n(static_cast<size_t>(b_count) * b_count, 0.0);
    for (uint32_t i = 0; i < b_count; ++i) {
        for (uint32_t j = 0; j < b_count; ++j) {
            double acc = 0.0;
            for (uint32_t l = 0; l < a_count; ++l) {
                acc += mm[static_cast<size_t>(l) * b_count + i] *
                       mm[static_cast<size_t>(l) * b_count + j];
            }
            n[static_cast<size_t>(i) * b_count + j] = acc;
        }
    }
    std::vector<double> evals;
    std::vector<double> evecs;
    if (!jacobi_eigen(n, b_count, 50u, evals, evecs)) {
        return GeometryStatus::Degenerate;
    }
    std::sort(evals.begin(), evals.end(), std::greater<double>());
    const uint32_t count = std::min(a_count, b_count);
    out.count = count;
    out.cosines.resize(count);
    out.angles_rad.resize(count);
    double sum_sq = 0.0;
    double sum_sin_sq = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        double cosv = std::sqrt(std::max(0.0, evals[i]));
        cosv = std::max(0.0, std::min(1.0, cosv));
        out.cosines[i] = cosv;
        const double theta = std::acos(cosv);
        out.angles_rad[i] = theta;
        sum_sq += theta * theta;
        sum_sin_sq += 1.0 - cosv * cosv;
    }
    out.max_angle_rad = count > 0u ? out.angles_rad[count - 1u] : 0.0;
    out.grassmann_distance = std::sqrt(sum_sq);
    out.chordal_distance = std::sqrt(sum_sin_sq);
    return GeometryStatus::Ok;
}

// -----------------------------------------------------------------------------
// 4. Bivector / head-pair coupling
// -----------------------------------------------------------------------------

GeometryStatus bivector_coupling(
        const float * a, uint32_t k, uint32_t max_planes, BivectorCoupling & out) {
    out = BivectorCoupling{};
    if (a == nullptr || k < 2u || k > kMaxTopK ||
        max_planes == 0u || max_planes > kMaxBivectorPlanes) {
        return GeometryStatus::InvalidArgument;
    }
    if (static_cast<uint64_t>(k) * k > kMaxGeometryElements) {
        return GeometryStatus::DimensionTooLarge;
    }
    if (!all_finite_f32(a, static_cast<size_t>(k) * k)) {
        return GeometryStatus::NonFiniteInput;
    }
    out.k = k;
    const uint32_t total_planes = k * (k - 1u) / 2u;
    out.plane_count = std::min(total_planes, max_planes);
    out.plane_energies.reserve(out.plane_count);
    out.plane_pairs.reserve(static_cast<size_t>(out.plane_count) * 2u);

    double sym_sq = 0.0;
    double skew_sq = 0.0;
    double total_sq = 0.0;
    double asym_sq = 0.0; // ||A + A^T||_F^2
    for (uint32_t i = 0; i < k; ++i) {
        const double aii = static_cast<double>(a[static_cast<size_t>(i) * k + i]);
        sym_sq += aii * aii;
        asym_sq += 4.0 * aii * aii;
        for (uint32_t j = 0; j < k; ++j) {
            const double aij = static_cast<double>(a[static_cast<size_t>(i) * k + j]);
            total_sq += aij * aij;
        }
        for (uint32_t j = i + 1u; j < k; ++j) {
            const double aij = static_cast<double>(a[static_cast<size_t>(i) * k + j]);
            const double aji = static_cast<double>(a[static_cast<size_t>(j) * k + i]);
            const double h = 0.5 * (aij + aji);
            const double s = 0.5 * (aij - aji);
            sym_sq += 2.0 * h * h;
            skew_sq += 2.0 * s * s;
            asym_sq += 2.0 * (aij + aji) * (aij + aji);
        }
    }
    out.total_norm = std::sqrt(total_sq);
    out.symmetric_norm = std::sqrt(sym_sq);
    out.skew_norm = std::sqrt(skew_sq);
    out.skew_fraction = out.skew_norm /
            std::max(out.total_norm, 1e-30);
    out.symmetry_ratio = std::sqrt(asym_sq) /
            std::max(2.0 * out.total_norm, 1e-30);

    uint32_t plane = 0;
    for (uint32_t i = 0; i < k && plane < out.plane_count; ++i) {
        for (uint32_t j = i + 1u; j < k && plane < out.plane_count; ++j) {
            const double aij = static_cast<double>(a[static_cast<size_t>(i) * k + j]);
            const double aji = static_cast<double>(a[static_cast<size_t>(j) * k + i]);
            const double s = 0.5 * (aij - aji);
            const double energy = 2.0 * s * s;
            out.plane_energies.push_back(energy);
            out.plane_pairs.push_back(i);
            out.plane_pairs.push_back(j);
            if (energy > out.dominant_energy) {
                out.dominant_energy = energy;
                out.dominant_plane = plane;
            }
            ++plane;
        }
    }
    return GeometryStatus::Ok;
}

// -----------------------------------------------------------------------------
// 5. Layer holonomy / Procrustes transport
// -----------------------------------------------------------------------------

GeometryStatus procrustes_transport(
        const float * a, const float * b, uint32_t k, uint32_t dims,
        ProcrustesTransport & out) {
    out = ProcrustesTransport{};
    if (a == nullptr || b == nullptr || k == 0u || k > kMaxTopK || dims == 0u) {
        return GeometryStatus::InvalidArgument;
    }
    if (static_cast<uint64_t>(k) * dims > kMaxGeometryElements) {
        return GeometryStatus::DimensionTooLarge;
    }
    if (!all_finite_f32(a, static_cast<size_t>(k) * dims) ||
        !all_finite_f32(b, static_cast<size_t>(k) * dims)) {
        return GeometryStatus::NonFiniteInput;
    }
    std::vector<double> aa(static_cast<size_t>(k) * dims);
    std::vector<double> bb(static_cast<size_t>(k) * dims);
    for (size_t i = 0; i < aa.size(); ++i) {
        aa[i] = static_cast<double>(a[i]);
        bb[i] = static_cast<double>(b[i]);
    }
    if (orthonormalize_rows(aa, k, dims) != k ||
        orthonormalize_rows(bb, k, dims) != k) {
        return GeometryStatus::Degenerate;
    }
    // M = B A^T (k x k); R = U V^T for M = U S V^T.
    std::vector<double> m(static_cast<size_t>(k) * k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            double acc = 0.0;
            for (uint32_t l = 0; l < dims; ++l) {
                acc += bb[static_cast<size_t>(i) * dims + l] *
                       aa[static_cast<size_t>(j) * dims + l];
            }
            m[static_cast<size_t>(i) * k + j] = acc;
        }
    }
    std::vector<double> u;
    std::vector<double> s;
    std::vector<double> v;
    if (!svd_square(m, k, u, s, v)) {
        return GeometryStatus::Degenerate;
    }
    // R = U V^T.
    std::vector<double> r(static_cast<size_t>(k) * k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            double acc = 0.0;
            for (uint32_t l = 0; l < k; ++l) {
                acc += u[static_cast<size_t>(i) * k + l] *
                       v[static_cast<size_t>(j) * k + l];
            }
            r[static_cast<size_t>(i) * k + j] = acc;
        }
    }
    // residual = ||R A - B||_F.
    double residual_sq = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t l = 0; l < dims; ++l) {
            double acc = 0.0;
            for (uint32_t j = 0; j < k; ++j) {
                acc += r[static_cast<size_t>(i) * k + j] *
                       aa[static_cast<size_t>(j) * dims + l];
            }
            const double diff = acc - bb[static_cast<size_t>(i) * dims + l];
            residual_sq += diff * diff;
        }
    }
    out.k = k;
    out.rotation = r;
    out.residual_frobenius = std::sqrt(residual_sq);
    out.angle_rad = rotation_angle(r, k);
    return GeometryStatus::Ok;
}

GeometryStatus layer_holonomy(
        const float * bases, uint32_t n_bases, uint32_t k, uint32_t dims,
        bool closed, HolonomySummary & out) {
    out = HolonomySummary{};
    if (bases == nullptr || n_bases < 2u || k == 0u || k > kMaxTopK || dims == 0u) {
        return GeometryStatus::InvalidArgument;
    }
    if (static_cast<uint64_t>(n_bases) * k * dims > kMaxGeometryElements) {
        return GeometryStatus::DimensionTooLarge;
    }
    if (!all_finite_f32(bases, static_cast<size_t>(n_bases) * k * dims)) {
        return GeometryStatus::NonFiniteInput;
    }
    const size_t block = static_cast<size_t>(k) * dims;
    const uint32_t pairs = closed ? n_bases : (n_bases - 1u);
    std::vector<double> cycle(static_cast<size_t>(k) * k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        cycle[static_cast<size_t>(i) * k + i] = 1.0;
    }
    out.k = k;
    out.closed = closed;
    out.steps = pairs;
    for (uint32_t p = 0; p < pairs; ++p) {
        const uint32_t lhs = p;
        const uint32_t rhs = (p + 1u) % n_bases;
        ProcrustesTransport tr;
        const GeometryStatus st = procrustes_transport(
                bases + static_cast<size_t>(lhs) * block,
                bases + static_cast<size_t>(rhs) * block,
                k, dims, tr);
        if (st != GeometryStatus::Ok) {
            out = HolonomySummary{};
            return st;
        }
        out.step_angles_rad.push_back(tr.angle_rad);
        cycle = matmul(tr.rotation, cycle, k);
    }
    out.cycle_rotation = cycle;
    double frob_sq = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            const double delta = cycle[static_cast<size_t>(i) * k + j] -
                    (i == j ? 1.0 : 0.0);
            frob_sq += delta * delta;
        }
    }
    out.holonomy_frobenius = std::sqrt(frob_sq);
    out.holonomy_angle_rad = rotation_angle(cycle, k);

    // closure = ||R_cycle B_0 - B_final||_F.
    const float * first = bases;
    const float * last = closed ? bases
            : bases + static_cast<size_t>(n_bases - 1u) * block;
    double closure_sq = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t l = 0; l < dims; ++l) {
            double acc = 0.0;
            for (uint32_t j = 0; j < k; ++j) {
                acc += cycle[static_cast<size_t>(i) * k + j] *
                       static_cast<double>(first[static_cast<size_t>(j) * dims + l]);
            }
            const double diff = acc -
                    static_cast<double>(last[static_cast<size_t>(i) * dims + l]);
            closure_sq += diff * diff;
        }
    }
    out.closure_residual = std::sqrt(closure_sq);
    return GeometryStatus::Ok;
}

// -----------------------------------------------------------------------------
// 6. Active vs gauge degrees of freedom
// -----------------------------------------------------------------------------

GeometryStatus active_vs_gauge_dof(
        const float * x, uint32_t n, uint32_t d,
        const float * w, uint32_t m,
        const GeometrySpectralConfig & cfg, ActiveGaugeDof & out) {
    out = ActiveGaugeDof{};
    if (!spectral_config_valid(cfg)) {
        return GeometryStatus::InvalidArgument;
    }
    if (w == nullptr) {
        return GeometryStatus::InvalidArgument;
    }
    const GeometryStatus st = validate_matrix(x, n, d, cfg.max_work_dim);
    if (st != GeometryStatus::Ok) {
        return st;
    }
    if (m == 0u || m > kMaxSpectralWorkDim) {
        return GeometryStatus::InvalidArgument;
    }
    if (static_cast<uint64_t>(m) * d > kMaxGeometryElements) {
        return GeometryStatus::DimensionTooLarge;
    }
    if (!all_finite_f32(w, static_cast<size_t>(m) * d)) {
        return GeometryStatus::NonFiniteInput;
    }

    std::vector<float> centered;
    const float * src = maybe_center(x, n, d, cfg.center, centered);

    // Orthonormal readout basis (rows).
    std::vector<double> wb(static_cast<size_t>(m) * d);
    for (size_t i = 0; i < wb.size(); ++i) {
        wb[i] = static_cast<double>(w[i]);
    }
    const uint32_t r = orthonormalize_rows(wb, m, d);
    if (r == 0u) {
        return GeometryStatus::Degenerate;
    }

    // Smaller Gram K of the hidden data.
    std::vector<double> gram;
    uint32_t mm = 0;
    build_gram(src, n, d, gram, mm);

    // Active eigenvalues are those of A = C^T C with C = X W^T (n x r) when
    // n <= d, or A = W K W^T (r x r) when d < n. Both have the same nonzero
    // spectrum as the active Gram in d dimensions.
    std::vector<double> active(static_cast<size_t>(r) * r, 0.0);
    std::vector<double> gauge(static_cast<size_t>(mm) * mm, 0.0);
    if (n <= d) {
        std::vector<double> c(static_cast<size_t>(n) * r, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t j = 0; j < r; ++j) {
                double acc = 0.0;
                for (uint32_t l = 0; l < d; ++l) {
                    acc += static_cast<double>(src[static_cast<size_t>(i) * d + l]) *
                           wb[static_cast<size_t>(j) * d + l];
                }
                c[static_cast<size_t>(i) * r + j] = acc;
            }
        }
        for (uint32_t i = 0; i < r; ++i) {
            for (uint32_t j = 0; j < r; ++j) {
                double acc = 0.0;
                for (uint32_t l = 0; l < n; ++l) {
                    acc += c[static_cast<size_t>(l) * r + i] *
                           c[static_cast<size_t>(l) * r + j];
                }
                active[static_cast<size_t>(i) * r + j] = acc;
            }
        }
        // Gauge operator: K - C C^T.
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                double acc = 0.0;
                for (uint32_t l = 0; l < r; ++l) {
                    acc += c[static_cast<size_t>(i) * r + l] *
                           c[static_cast<size_t>(j) * r + l];
                }
                gauge[static_cast<size_t>(i) * mm + j] =
                        gram[static_cast<size_t>(i) * mm + j] - acc;
            }
        }
    } else {
        // K = X^T X (d x d). T = K W^T (d x r), A = W T (r x r).
        std::vector<double> t(static_cast<size_t>(d) * r, 0.0);
        for (uint32_t i = 0; i < d; ++i) {
            for (uint32_t j = 0; j < r; ++j) {
                double acc = 0.0;
                for (uint32_t l = 0; l < d; ++l) {
                    acc += gram[static_cast<size_t>(i) * d + l] *
                           wb[static_cast<size_t>(j) * d + l];
                }
                t[static_cast<size_t>(i) * r + j] = acc;
            }
        }
        for (uint32_t i = 0; i < r; ++i) {
            for (uint32_t j = 0; j < r; ++j) {
                double acc = 0.0;
                for (uint32_t l = 0; l < d; ++l) {
                    acc += wb[static_cast<size_t>(i) * d + l] *
                           t[static_cast<size_t>(l) * r + j];
                }
                active[static_cast<size_t>(i) * r + j] = acc;
            }
        }
        // K P = (K W^T) W = T W (d x d); P K P = W^T A W.
        std::vector<double> kp(static_cast<size_t>(d) * d, 0.0);
        for (uint32_t i = 0; i < d; ++i) {
            for (uint32_t j = 0; j < d; ++j) {
                double acc = 0.0;
                for (uint32_t l = 0; l < r; ++l) {
                    acc += t[static_cast<size_t>(i) * r + l] *
                           wb[static_cast<size_t>(l) * d + j];
                }
                kp[static_cast<size_t>(i) * d + j] = acc;
            }
        }
        // tmp = A W (r x d), then P K P = W^T tmp.
        std::vector<double> tmp(static_cast<size_t>(r) * d, 0.0);
        for (uint32_t i = 0; i < r; ++i) {
            for (uint32_t j = 0; j < d; ++j) {
                double acc = 0.0;
                for (uint32_t l = 0; l < r; ++l) {
                    acc += active[static_cast<size_t>(i) * r + l] *
                           wb[static_cast<size_t>(l) * d + j];
                }
                tmp[static_cast<size_t>(i) * d + j] = acc;
            }
        }
        for (uint32_t i = 0; i < d; ++i) {
            for (uint32_t j = 0; j < d; ++j) {
                double pkp = 0.0;
                for (uint32_t l = 0; l < r; ++l) {
                    pkp += wb[static_cast<size_t>(l) * d + i] *
                           tmp[static_cast<size_t>(l) * d + j];
                }
                gauge[static_cast<size_t>(i) * d + j] =
                        gram[static_cast<size_t>(i) * d + j] -
                        kp[static_cast<size_t>(i) * d + j] -
                        kp[static_cast<size_t>(j) * d + i] + pkp;
            }
        }
    }

    double total = 0.0;
    for (uint32_t i = 0; i < mm; ++i) {
        total += gram[static_cast<size_t>(i) * mm + i];
    }
    double active_trace = 0.0;
    for (uint32_t i = 0; i < r; ++i) {
        active_trace += active[static_cast<size_t>(i) * r + i];
    }
    if (!(total > 0.0)) {
        return GeometryStatus::Degenerate;
    }
    double gauge_trace = total - active_trace;
    const double tol = 1e-9 * std::max(1.0, total);
    if (gauge_trace < -tol) {
        return GeometryStatus::Degenerate;
    }
    gauge_trace = std::max(0.0, gauge_trace);

    GeometrySpectralSummary hidden_summary;
    GeometryStatus s = summary_from_symmetric(
            gram, mm, d, n, cfg.center, cfg.top_k, cfg.rank_tolerance,
            cfg.max_jacobi_sweeps, hidden_summary);
    if (s != GeometryStatus::Ok) {
        return s;
    }
    GeometrySpectralSummary active_summary;
    s = summary_from_symmetric(
            active, r, r, n, cfg.center, cfg.top_k, cfg.rank_tolerance,
            cfg.max_jacobi_sweeps, active_summary);
    if (s != GeometryStatus::Ok) {
        return s;
    }
    GeometrySpectralSummary gauge_summary;
    s = summary_from_symmetric(
            gauge, mm, d, n, cfg.center, cfg.top_k, cfg.rank_tolerance,
            cfg.max_jacobi_sweeps, gauge_summary);
    if (s != GeometryStatus::Ok) {
        return s;
    }

    out.hidden_samples = n;
    out.hidden_dims = d;
    out.readout_rank = r;
    out.hidden_rank = hidden_summary.rank;
    out.total_variance = total;
    out.active_variance = active_trace;
    out.gauge_variance = gauge_trace;
    out.active_fraction = active_trace / total;
    out.gauge_fraction = gauge_trace / total;
    out.hidden_effective_rank = hidden_summary.effective_rank;
    out.active_effective_rank = active_summary.effective_rank;
    out.gauge_effective_rank = gauge_summary.effective_rank;
    return GeometryStatus::Ok;
}

// -----------------------------------------------------------------------------
// 7. Rank recommendation for MPS / CKV
// -----------------------------------------------------------------------------

GeometryStatus recommend_rank_from_spectrum(
        const double * singular_values, uint32_t count,
        double max_rel_error, uint32_t cap, RankRecommendation & out) {
    out = RankRecommendation{};
    if (singular_values == nullptr || count == 0u || cap == 0u) {
        return GeometryStatus::InvalidArgument;
    }
    if (!std::isfinite(max_rel_error) || max_rel_error < 0.0 || max_rel_error > 1.0) {
        return GeometryStatus::InvalidArgument;
    }
    double total = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const double v = singular_values[i];
        if (!std::isfinite(v) || v < 0.0) {
            return GeometryStatus::NonFiniteInput;
        }
        total += v * v;
    }
    out.cap = cap;
    out.spectrum_size = count;
    out.max_rel_error = max_rel_error;
    if (!(total > 0.0)) {
        return GeometryStatus::RankUnachievable;
    }
    const double bound = max_rel_error * max_rel_error;
    const uint32_t effective_cap = std::min(cap, count);
    double retained = 0.0;
    for (uint32_t r = 1; r <= effective_cap; ++r) {
        const double v = singular_values[r - 1u];
        retained += v * v;
        const double discarded = std::max(0.0, 1.0 - retained / total);
        if (discarded <= bound + 1e-12) {
            out.rank = r;
            out.discarded_energy_ratio = discarded;
            out.retained_energy_ratio = retained / total;
            out.feasible = true;
            return GeometryStatus::Ok;
        }
    }
    out.discarded_energy_ratio =
            std::max(0.0, 1.0 - retained / total);
    out.retained_energy_ratio = retained / total;
    out.feasible = false;
    return GeometryStatus::RankUnachievable;
}

GeometryStatus recommend_rank_from_fractions(
        const double * top_energy_fractions, uint32_t count,
        double max_rel_error, uint32_t cap, RankRecommendation & out) {
    out = RankRecommendation{};
    if (top_energy_fractions == nullptr || count == 0u || cap == 0u) {
        return GeometryStatus::InvalidArgument;
    }
    if (!std::isfinite(max_rel_error) || max_rel_error < 0.0 || max_rel_error > 1.0) {
        return GeometryStatus::InvalidArgument;
    }
    double prefix = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const double f = top_energy_fractions[i];
        if (!std::isfinite(f) || f < 0.0 || f > 1.0 + 1e-12) {
            return GeometryStatus::NonFiniteInput;
        }
        prefix += f;
        if (prefix > 1.0 + 1e-9) {
            return GeometryStatus::InvalidArgument;
        }
    }
    out.cap = cap;
    out.spectrum_size = count;
    out.max_rel_error = max_rel_error;
    const double bound = max_rel_error * max_rel_error;
    const uint32_t effective_cap = std::min(cap, count);
    double cumulative = 0.0;
    for (uint32_t r = 1; r <= effective_cap; ++r) {
        cumulative += top_energy_fractions[r - 1u];
        const double discarded = std::max(0.0, 1.0 - cumulative);
        if (discarded <= bound + 1e-12) {
            out.rank = r;
            out.discarded_energy_ratio = discarded;
            out.retained_energy_ratio = cumulative;
            out.feasible = true;
            return GeometryStatus::Ok;
        }
    }
    out.discarded_energy_ratio = std::max(0.0, 1.0 - cumulative);
    out.retained_energy_ratio = cumulative;
    out.feasible = false;
    out.tail_unknown = true;
    return GeometryStatus::RankUnachievable;
}

GeometryStatus recommend_rank_matched_control(
        const double * singular_values, uint32_t count,
        double max_rel_error, RankRecommendation & out) {
    out = RankRecommendation{};
    if (singular_values == nullptr || count == 0u) {
        return GeometryStatus::InvalidArgument;
    }
    if (!std::isfinite(max_rel_error) || max_rel_error < 0.0 || max_rel_error > 1.0) {
        return GeometryStatus::InvalidArgument;
    }
    double total = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const double v = singular_values[i];
        if (!std::isfinite(v) || v < 0.0) {
            return GeometryStatus::NonFiniteInput;
        }
        total += v * v;
    }
    out.cap = 1u;
    out.spectrum_size = count;
    out.max_rel_error = max_rel_error;
    out.matched_control = true;
    if (!(total > 0.0)) {
        return GeometryStatus::RankUnachievable;
    }
    const double retained = singular_values[0] * singular_values[0];
    out.rank = 1u;
    out.retained_energy_ratio = retained / total;
    out.discarded_energy_ratio = std::max(0.0, 1.0 - retained / total);
    out.feasible = out.discarded_energy_ratio <=
            max_rel_error * max_rel_error + 1e-12;
    return GeometryStatus::Ok;
}

// -----------------------------------------------------------------------------
// 8. Subspace steering (Plan 47 L4)
// -----------------------------------------------------------------------------

namespace {

double dot_f64(const double * a, const double * b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

double norm_f64(const double * a, uint32_t n) {
    return std::sqrt(std::max(0.0, dot_f64(a, a, n)));
}

} // namespace

GeometryStatus subspace_steer_direction(
        const float * direction, uint32_t dims,
        const float * basis, uint32_t basis_count,
        const float * hidden, uint32_t hidden_len,
        const SubspaceSteerConfig & cfg,
        std::vector<float> & out_delta,
        SubspaceSteerResult & out) {
    out = SubspaceSteerResult{};
    out_delta.clear();
    out.dims = dims;
    out.basis_count = basis_count;

    if (direction == nullptr || basis == nullptr || hidden == nullptr ||
        dims == 0u || hidden_len != dims) {
        return GeometryStatus::InvalidArgument;
    }
    if (dims > kMaxGeometryElements) {
        return GeometryStatus::DimensionTooLarge;
    }
    if (basis_count == 0u) {
        return GeometryStatus::EmptyInput;
    }
    if (basis_count > kMaxTopK || basis_count > dims) {
        return GeometryStatus::InvalidArgument;
    }
    if (!std::isfinite(cfg.max_norm_ratio) ||
        cfg.max_norm_ratio < 0.0 || cfg.max_norm_ratio > 1.0) {
        return GeometryStatus::InvalidArgument;
    }
    if (!std::isfinite(cfg.rank_tolerance) ||
        cfg.rank_tolerance < 0.0 || cfg.rank_tolerance >= 1.0) {
        return GeometryStatus::InvalidArgument;
    }
    if (!all_finite_f32(direction, dims) ||
        !all_finite_f32(hidden, dims) ||
        !all_finite_f32(basis, static_cast<size_t>(basis_count) * dims)) {
        return GeometryStatus::NonFiniteInput;
    }

    std::vector<double> h(dims);
    for (uint32_t i = 0; i < dims; ++i) {
        h[i] = static_cast<double>(hidden[i]);
    }
    const double h_sq = dot_f64(h.data(), h.data(), dims);
    out.hidden_norm = std::sqrt(std::max(0.0, h_sq));
    if (!(out.hidden_norm > 1e-12) || !std::isfinite(out.hidden_norm)) {
        return GeometryStatus::Degenerate;
    }

    std::vector<double> v(dims);
    for (uint32_t i = 0; i < dims; ++i) {
        v[i] = static_cast<double>(direction[i]);
    }
    out.direction_norm = norm_f64(v.data(), dims);
    if (!(out.direction_norm > 1e-12) || !std::isfinite(out.direction_norm)) {
        return GeometryStatus::Degenerate;
    }

    if (!cfg.enabled) {
        out.disabled = true;
        out_delta.assign(dims, 0.0f);
        return GeometryStatus::Ok;
    }

    // Copy + two-pass MGS; dependent rows are dropped by residual threshold.
    std::vector<double> b(static_cast<size_t>(basis_count) * dims);
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = static_cast<double>(basis[i]);
    }
    uint32_t kept = 0;
    for (uint32_t i = 0; i < basis_count; ++i) {
        double * ri = b.data() + static_cast<size_t>(i) * dims;
        const double initial = norm_f64(ri, dims);
        if (!(initial > 1e-30)) {
            continue;
        }
        if (cfg.reorthogonalize) {
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t p = 0; p < kept; ++p) {
                    const double * rp = b.data() + static_cast<size_t>(p) * dims;
                    const double proj = dot_f64(ri, rp, dims);
                    for (uint32_t j = 0; j < dims; ++j) {
                        ri[j] -= proj * rp[j];
                    }
                }
            }
        }
        const double nrm = norm_f64(ri, dims);
        if (!(nrm > cfg.rank_tolerance * initial)) {
            continue;
        }
        for (uint32_t j = 0; j < dims; ++j) {
            ri[j] /= nrm;
        }
        if (kept != i) {
            double * rk = b.data() + static_cast<size_t>(kept) * dims;
            for (uint32_t j = 0; j < dims; ++j) {
                rk[j] = ri[j];
                ri[j] = 0.0;
            }
        }
        ++kept;
    }
    out.effective_rank = kept;
    if (kept == 0u) {
        return GeometryStatus::Degenerate;
    }

    // Orthogonal projection of direction onto the retained subspace.
    std::vector<double> proj(dims, 0.0);
    for (uint32_t p = 0; p < kept; ++p) {
        const double * rp = b.data() + static_cast<size_t>(p) * dims;
        const double c = dot_f64(v.data(), rp, dims);
        for (uint32_t j = 0; j < dims; ++j) {
            proj[j] += c * rp[j];
        }
    }
    out.projected_norm = norm_f64(proj.data(), dims);
    if (!std::isfinite(out.projected_norm)) {
        return GeometryStatus::Degenerate;
    }

    {
        double resid_sq = 0.0;
        for (uint32_t j = 0; j < dims; ++j) {
            const double r = v[j] - proj[j];
            resid_sq += r * r;
        }
        out.residual_fraction = std::sqrt(resid_sq) / out.direction_norm;
    }

    if (out.projected_norm <= 1e-12 * out.direction_norm) {
        out.zero_projection = true;
        out_delta.assign(dims, 0.0f);
        return GeometryStatus::Ok;
    }

    if (cfg.project_out_hidden) {
        for (int pass = 0; pass < 2; ++pass) {
            const double proj_h = dot_f64(proj.data(), h.data(), dims) / h_sq;
            for (uint32_t j = 0; j < dims; ++j) {
                proj[j] -= proj_h * h[j];
            }
        }
        out.projected_norm = norm_f64(proj.data(), dims);
        if (!std::isfinite(out.projected_norm)) {
            return GeometryStatus::Degenerate;
        }
        if (out.projected_norm <= 1e-12 * out.direction_norm) {
            out.zero_projection = true;
            out_delta.assign(dims, 0.0f);
            return GeometryStatus::Ok;
        }
    }

    // Informative for both modes: how much of the (capped) steer lies along the
    // base hidden direction. The cap only rescales, so the cosine is final.
    if (out.projected_norm > 0.0) {
        out.max_hidden_cosine = std::fabs(dot_f64(proj.data(), h.data(), dims)) /
                (out.projected_norm * out.hidden_norm);
    }

    const double cap = cfg.max_norm_ratio * out.hidden_norm;
    double scale = 1.0;
    if (out.projected_norm > cap) {
        scale = (cap > 0.0) ? (cap / out.projected_norm) : 0.0;
        out.clamped = true;
    }
    out.applied_norm = out.projected_norm * scale;
    out.norm_ratio = out.applied_norm / out.hidden_norm;

    out_delta.resize(dims);
    for (uint32_t j = 0; j < dims; ++j) {
        const double d = proj[j] * scale;
        if (!std::isfinite(d)) {
            out_delta.clear();
            return GeometryStatus::Degenerate;
        }
        out_delta[j] = static_cast<float>(d);
    }

    // float32 rounding can push the realized norm past the cap by 1 ULP.
    auto realized_norm = [&]() {
        double s = 0.0;
        for (uint32_t j = 0; j < dims; ++j) {
            const double f = static_cast<double>(out_delta[j]);
            s += f * f;
        }
        return std::sqrt(s);
    };
    double realized = realized_norm();
    if (realized > cap && realized > 0.0) {
        const double shrink = (cap * 0.999999) / realized;
        for (uint32_t j = 0; j < dims; ++j) {
            out_delta[j] = static_cast<float>(static_cast<double>(out_delta[j]) * shrink);
        }
        realized = realized_norm();
    }
    out.applied_norm = realized;
    out.norm_ratio = (out.hidden_norm > 0.0) ? (realized / out.hidden_norm) : 0.0;
    return GeometryStatus::Ok;
}

// -----------------------------------------------------------------------------
// 9. Opt-in latent retrieval seam (N3b)
// -----------------------------------------------------------------------------

namespace {

// Deterministic SplitMix64 + Box-Muller RNG, identical to the frozen N3
// matched-control driver so control arms reproduce bit-identically for the
// same control_seed.
struct RetrievalRng {
    uint64_t s;
    explicit RetrievalRng(uint64_t seed)
            : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
    double normal() {
        const double u1 = std::max(uniform(), 1e-300);
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }
};

std::vector<uint32_t> retrieval_rand_perm(RetrievalRng & r, uint32_t d) {
    std::vector<uint32_t> p(d);
    for (uint32_t i = 0; i < d; ++i) {
        p[i] = i;
    }
    for (uint32_t i = d; i > 1; --i) {
        const uint32_t j = static_cast<uint32_t>(r.next() % i);
        std::swap(p[i - 1], p[j]);
    }
    return p;
}

std::vector<double> retrieval_rand_unit(RetrievalRng & r, uint32_t d) {
    std::vector<double> v(d);
    for (uint32_t i = 0; i < d; ++i) {
        v[i] = r.normal();
    }
    const double n = norm_f64(v.data(), d);
    if (n > 0.0) {
        for (double & x : v) {
            x /= n;
        }
    }
    return v;
}

GeometryStatus fail_retrieval(LatentRetrievalResult & out,
                              GeometryStatus status) {
    out = LatentRetrievalResult{};
    out.status = status;
    return status;
}

} // namespace

GeometryStatus retrieve_latent_value(
        const double                * keys,
        const double                * values,
        uint32_t                      count,
        uint32_t                      dims,
        const double                * query,
        const LatentRetrievalConfig & cfg,
        LatentRetrievalResult       & out) {
    out = LatentRetrievalResult{};
    if (!cfg.enabled) {
        out.status = GeometryStatus::Disabled;
        return GeometryStatus::Disabled;
    }
    if (keys == nullptr || values == nullptr || query == nullptr) {
        return fail_retrieval(out, GeometryStatus::InvalidArgument);
    }
    if (count == 0u || dims == 0u) {
        return fail_retrieval(out, GeometryStatus::EmptyInput);
    }
    if (count > kMaxTrackerSamples || dims > kMaxTrackerDims ||
        static_cast<uint64_t>(count) * static_cast<uint64_t>(dims) >
                static_cast<uint64_t>(kMaxGeometryElements)) {
        return fail_retrieval(out, GeometryStatus::DimensionTooLarge);
    }
    const uint32_t control_raw = static_cast<uint32_t>(cfg.control);
    if (cfg.basis_rank == 0u || cfg.basis_rank > kMaxTopK ||
        control_raw > static_cast<uint32_t>(RetrievalControl::NoInfo)) {
        return fail_retrieval(out, GeometryStatus::InvalidArgument);
    }
    const size_t total = static_cast<size_t>(count) * dims;
    if (!all_finite_f64(keys, total) || !all_finite_f64(values, total) ||
        !all_finite_f64(query, dims)) {
        return fail_retrieval(out, GeometryStatus::NonFiniteInput);
    }

    GeometryTrackerConfig tcfg;
    tcfg.max_samples = count;
    tcfg.max_dims = dims;
    tcfg.top_k = cfg.basis_rank;
    tcfg.center = cfg.center;
    tcfg.ema_sketch = false;
    GeometryTracker tracker(tcfg);
    const GeometryStatus tracker_cfg = tracker.config_status();
    if (tracker_cfg != GeometryStatus::Ok) {
        return fail_retrieval(out, tracker_cfg);
    }
    std::vector<float> row(dims);
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = 0; j < dims; ++j) {
            row[j] = static_cast<float>(keys[static_cast<size_t>(i) * dims + j]);
        }
        const GeometryStatus st = tracker.add_row(row.data(), dims);
        if (st != GeometryStatus::Ok) {
            return fail_retrieval(out, st);
        }
    }

    std::vector<float> basis;
    const uint32_t requested_k = std::min<uint32_t>(cfg.basis_rank, count);
    const GeometryStatus bst = tracker.basis(requested_k, basis);
    if (bst != GeometryStatus::Ok) {
        return fail_retrieval(out, bst);
    }
    const uint32_t rank = dims ? static_cast<uint32_t>(basis.size() / dims) : 0u;
    if (rank == 0u || basis.size() != static_cast<size_t>(rank) * dims) {
        return fail_retrieval(out, GeometryStatus::Degenerate);
    }

    RetrievalRng r(cfg.control_seed);
    bool use_no_info = false;
    if (cfg.control != RetrievalControl::None) {
        // Match N3 RNG consumption order: draw the permutation first, then the
        // random probe for NoInfo.
        const std::vector<uint32_t> perm = retrieval_rand_perm(r, dims);
        if (cfg.control == RetrievalControl::ShuffleBasis) {
            std::vector<float> b2 = basis;
            for (uint32_t i = 0; i < rank; ++i) {
                for (uint32_t j = 0; j < dims; ++j) {
                    b2[static_cast<size_t>(i) * dims + j] =
                            basis[static_cast<size_t>(i) * dims + perm[j]];
                }
            }
            basis = b2;
        } else if (cfg.control == RetrievalControl::NoInfo) {
            use_no_info = true;
        }
    }

    std::vector<double> probe(query, query + dims);
    if (use_no_info) {
        probe = retrieval_rand_unit(r, dims);
    }
    std::vector<double> proj(dims, 0.0);
    for (uint32_t i = 0; i < rank; ++i) {
        double c = 0.0;
        for (uint32_t j = 0; j < dims; ++j) {
            c += probe[j] * static_cast<double>(
                    basis[static_cast<size_t>(i) * dims + j]);
        }
        for (uint32_t j = 0; j < dims; ++j) {
            proj[j] += c * static_cast<double>(
                    basis[static_cast<size_t>(i) * dims + j]);
        }
    }
    if (norm_f64(proj.data(), dims) < 1e-12) {
        proj = probe;
    }
    const double proj_norm = std::max(norm_f64(proj.data(), dims), 1e-12);

    uint32_t best = 0;
    double best_cos = -2.0;
    for (uint32_t i = 0; i < count; ++i) {
        const double * key = keys + static_cast<size_t>(i) * dims;
        const double key_norm = std::max(norm_f64(key, dims), 1e-12);
        const double c = dot_f64(proj.data(), key, dims) /
                         (proj_norm * key_norm);
        if (c > best_cos) {
            best_cos = c;
            best = i;
        }
    }
    const double * selected_value = values + static_cast<size_t>(best) * dims;
    if (!all_finite_f64(selected_value, dims)) {
        return fail_retrieval(out, GeometryStatus::NonFiniteInput);
    }

    out.status = GeometryStatus::Ok;
    out.selected_index = best;
    out.basis_rank = rank;
    out.best_cosine = best_cos;
    out.evaluations = static_cast<uint64_t>(count) + 2u;
    out.control_applied = (cfg.control != RetrievalControl::None);
    out.denoised_query = std::move(proj);
    out.value.assign(selected_value, selected_value + dims);
    return GeometryStatus::Ok;
}

} // namespace geometry
} // namespace cyber_llama
