// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module latent_geometry; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for cyber_llama::geometry (latent geometry).
// Zero external test framework dependencies.
//
// Covers: spectral summary formulas, known-rank / sphere manifolds, d = 1024
// ambient support, NaN/empty fail-closed, cut-wire zeroed dimension, shuffled
// data, streaming tracker determinism / bounded memory / ring wrap, principal
// angles, bivector planes, Procrustes transport and holonomy, active-vs-gauge
// DOF and rank recommendations.

#include "cyber_llama/latent_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line, const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::geometry;

// Deterministic LCG (independent of module code).
uint64_t g_lcg = 0x123456789ABCDEF0ULL;
double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}
float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

std::vector<float> make_lowrank(uint32_t n, uint32_t d, uint32_t r,
                               const std::vector<double> & svals) {
    std::vector<double> left(static_cast<size_t>(n) * r);
    std::vector<double> right(static_cast<size_t>(r) * d);
    for (double & v : left)  v = next_val(-1.0f, 1.0f);
    for (double & v : right) v = next_val(-1.0f, 1.0f);
    // Orthonormal left columns and right rows so the singular values are
    // exactly svals (up to float rounding).
    for (uint32_t k = 0; k < r; ++k) {
        for (uint32_t p = 0; p < k; ++p) {
            double proj = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                proj += left[static_cast<size_t>(i) * r + p] *
                        left[static_cast<size_t>(i) * r + k];
            }
            for (uint32_t i = 0; i < n; ++i) {
                left[static_cast<size_t>(i) * r + k] -=
                        proj * left[static_cast<size_t>(i) * r + p];
            }
        }
        double nrm = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const double v = left[static_cast<size_t>(i) * r + k];
            nrm += v * v;
        }
        nrm = std::sqrt(nrm);
        for (uint32_t i = 0; i < n; ++i) {
            left[static_cast<size_t>(i) * r + k] /= nrm;
        }
    }
    for (uint32_t k = 0; k < r; ++k) {
        for (uint32_t p = 0; p < k; ++p) {
            double proj = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                proj += right[static_cast<size_t>(p) * d + j] *
                        right[static_cast<size_t>(k) * d + j];
            }
            for (uint32_t j = 0; j < d; ++j) {
                right[static_cast<size_t>(k) * d + j] -=
                        proj * right[static_cast<size_t>(p) * d + j];
            }
        }
        double nrm = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            const double v = right[static_cast<size_t>(k) * d + j];
            nrm += v * v;
        }
        nrm = std::sqrt(nrm);
        for (uint32_t j = 0; j < d; ++j) {
            right[static_cast<size_t>(k) * d + j] /= nrm;
        }
    }
    std::vector<float> a(static_cast<size_t>(n) * d, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < r; ++k) {
                s += left[static_cast<size_t>(i) * r + k] * svals[k] *
                     right[static_cast<size_t>(k) * d + j];
            }
            a[static_cast<size_t>(i) * d + j] = static_cast<float>(s);
        }
    }
    return a;
}

std::vector<float> shuffle_copy(std::vector<float> v) {
    for (size_t i = v.size(); i > 1; --i) {
        const size_t j = static_cast<size_t>(next_unit() * static_cast<double>(i));
        std::swap(v[i - 1], v[j]);
    }
    return v;
}

bool approx(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

double dot(const std::vector<float> & a, const std::vector<float> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

// ---------------------------------------------------------------------------
// 1. Spectral summary
// ---------------------------------------------------------------------------

void test_spectral_exact_formulas() {
    // Diagonal 4x4 with singular values 3, 1, 1, 1.
    const float diag[16] = {
        3, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    GeometrySpectralConfig cfg;
    cfg.top_k = 4;
    GeometrySpectralSummary s;
    CHECK(spectral_summary(diag, 4, 4, cfg, s) == GeometryStatus::Ok);
    CHECK(s.rank == 4);
    CHECK_MSG(approx(s.total_energy, 12.0, 1e-9), "trace energy");
    CHECK_MSG(approx(s.stable_rank, 12.0 / 9.0, 1e-9), "stable rank");
    CHECK_MSG(approx(s.participation_ratio, 144.0 / 84.0, 1e-9), "participation ratio");
    const double p[4] = {9.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0};
    double entropy = 0.0;
    for (double pi : p) {
        entropy -= pi * std::log(pi);
    }
    CHECK_MSG(approx(s.effective_rank, std::exp(entropy), 1e-9), "effective rank");
    CHECK_MSG(approx(s.explained_energy, 1.0, 1e-12), "explained energy");
    CHECK(s.top_energy_fractions.size() == 4);
    CHECK_MSG(approx(s.top_energy_fractions[0], 0.75, 1e-12), "top fraction");
    CHECK(s.ambient_dim == 4 && s.n_samples == 4);
}

void test_spectral_known_rank_and_manifolds() {
    const std::vector<double> svals = {1.0, 0.8, 0.5, 0.3};
    const std::vector<float> a = make_lowrank(48, 32, 4, svals);
    GeometrySpectralConfig cfg;
    cfg.top_k = 6;
    GeometrySpectralSummary s;
    CHECK(spectral_summary(a.data(), 48, 32, cfg, s) == GeometryStatus::Ok);
    CHECK_MSG(s.rank == 4, "rank of exact rank-4 data");
    CHECK_MSG(approx(s.explained_energy, 1.0, 1e-9), "rank-4 explained energy");
    CHECK(s.top_energy_fractions.size() == 6);
    CHECK_MSG(approx(s.top_energy_fractions[0],
                     1.0 / (1.0 + 0.64 + 0.25 + 0.09), 1e-6), "first fraction");
    CHECK(s.stable_rank >= 1.0 && s.stable_rank <= 4.0);
    CHECK(s.participation_ratio >= 1.0 && s.participation_ratio <= 4.0);
    CHECK(s.effective_rank >= 1.0 && s.effective_rank <= 4.0);

    // Sphere manifold: points on S^2 embedded in R^8 span exactly 3 dimensions.
    constexpr uint32_t d = 8;
    constexpr uint32_t n = 40;
    std::vector<float> sphere(static_cast<size_t>(n) * d, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        const double theta = 2.0 * 3.14159265358979323846 * (i + 0.5) / n;
        const double phi = 3.14159265358979323846 * (i + 0.5) / n;
        sphere[static_cast<size_t>(i) * d + 0] = static_cast<float>(std::sin(phi) * std::cos(theta));
        sphere[static_cast<size_t>(i) * d + 1] = static_cast<float>(std::sin(phi) * std::sin(theta));
        sphere[static_cast<size_t>(i) * d + 2] = static_cast<float>(std::cos(phi));
    }
    GeometrySpectralSummary sphere_s;
    CHECK(spectral_summary(sphere.data(), n, d, cfg, sphere_s) == GeometryStatus::Ok);
    CHECK_MSG(sphere_s.rank == 3, "sphere manifold rank is 3");
    CHECK_MSG(approx(sphere_s.explained_energy, 1.0, 1e-9), "sphere explained energy");
}

void test_spectral_large_ambient() {
    // d = 1024 is supported because the Gram is min(n, d) = 64.
    const std::vector<float> a = make_lowrank(64, 1024, 4, {1.0, 0.7, 0.4, 0.2});
    GeometrySpectralConfig cfg;
    cfg.top_k = 5;
    GeometrySpectralSummary s;
    CHECK(spectral_summary(a.data(), 64, 1024, cfg, s) == GeometryStatus::Ok);
    CHECK_MSG(s.rank == 4, "rank in d=1024");
    CHECK(s.ambient_dim == 1024 && s.n_samples == 64);
    CHECK_MSG(approx(s.top_energy_fractions[0], 1.0 / (1.0 + 0.49 + 0.16 + 0.04), 1e-6),
              "d=1024 first fraction");
}

void test_spectral_centering() {
    // Large common mean plus 3 varying directions: uncentered rank 4, centered 3.
    const std::vector<float> a = make_lowrank(32, 12, 3, {1.0, 0.6, 0.3});
    std::vector<float> shifted = a;
    for (size_t i = 0; i < shifted.size(); ++i) {
        shifted[i] += 5.0f;
    }
    GeometrySpectralConfig raw;
    raw.top_k = 4;
    GeometrySpectralConfig centered = raw;
    centered.center = true;
    // The +5 offset costs float precision when the mean is subtracted; keep the
    // rank tolerance well above that roundoff but far below the true spectrum.
    centered.rank_tolerance = 1e-4;
    GeometrySpectralSummary s_raw, s_centered;
    CHECK(spectral_summary(shifted.data(), 32, 12, raw, s_raw) == GeometryStatus::Ok);
    CHECK(spectral_summary(shifted.data(), 32, 12, centered, s_centered) == GeometryStatus::Ok);
    CHECK_MSG(s_raw.rank == 4, "mean direction adds one uncentered rank");
    CHECK_MSG(s_centered.rank == 3, "centered rank recovers latent rank");
    CHECK(s_centered.centered && !s_raw.centered);
}

void test_spectral_fail_closed() {
    GeometrySpectralConfig cfg;
    std::vector<float> a(16, 1.0f);
    GeometrySpectralSummary s;
    s.rank = 99;
    s.top_energy_fractions = {1.0};

    CHECK(spectral_summary(nullptr, 4, 4, cfg, s) == GeometryStatus::InvalidArgument);
    CHECK(s.rank == 0 && s.top_energy_fractions.empty());

    CHECK(spectral_summary(a.data(), 0, 4, cfg, s) == GeometryStatus::EmptyInput);
    CHECK(s.rank == 0);

    a[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(spectral_summary(a.data(), 4, 4, cfg, s) == GeometryStatus::NonFiniteInput);
    CHECK(s.rank == 0 && s.top_energy_fractions.empty());

    a[5] = 1.0f;
    GeometrySpectralConfig bad = cfg;
    bad.max_work_dim = 3;
    CHECK(spectral_summary(a.data(), 4, 4, bad, s) == GeometryStatus::DimensionTooLarge);

    bad = cfg;
    bad.top_k = kMaxTopK + 1;
    CHECK(spectral_summary(a.data(), 4, 4, bad, s) == GeometryStatus::InvalidArgument);
}

void test_spectral_cutwire_and_shuffle() {
    const std::vector<double> svals = {1.0, 0.8, 0.6, 0.4};
    const std::vector<float> a = make_lowrank(40, 24, 4, svals);
    GeometrySpectralConfig cfg;
    cfg.top_k = 8;
    GeometrySpectralSummary s;
    CHECK(spectral_summary(a.data(), 40, 24, cfg, s) == GeometryStatus::Ok);
    CHECK(s.rank == 4);

    // Cut-wire CW_47_01: zero one rank-carrying direction.
    const std::vector<float> cut = make_lowrank(40, 24, 4, {1.0, 0.8, 0.6, 0.0});
    GeometrySpectralSummary s_cut;
    CHECK(spectral_summary(cut.data(), 40, 24, cfg, s_cut) == GeometryStatus::Ok);
    CHECK_MSG(s_cut.rank == 3, "zeroed dimension drops rank");
    CHECK_MSG(s_cut.stable_rank < s.stable_rank, "stable rank responds to cut-wire");

    // Matched control: shuffled entries destroy the low-rank structure.
    const std::vector<float> shuffled = shuffle_copy(a);
    GeometrySpectralSummary s_shuf;
    CHECK(spectral_summary(shuffled.data(), 40, 24, cfg, s_shuf) == GeometryStatus::Ok);
    CHECK_MSG(s_shuf.rank > s.rank, "shuffled data raises numerical rank");
    CHECK_MSG(s_shuf.top_energy_fractions[0] < s.top_energy_fractions[0],
              "shuffled data lowers top energy fraction");

    // Determinism: identical input -> identical output.
    GeometrySpectralSummary s2;
    CHECK(spectral_summary(a.data(), 40, 24, cfg, s2) == GeometryStatus::Ok);
    CHECK(s2.rank == s.rank && s2.stable_rank == s.stable_rank &&
          s2.effective_rank == s.effective_rank &&
          s2.top_energy_fractions == s.top_energy_fractions);
}

// ---------------------------------------------------------------------------
// 2. Streaming tracker
// ---------------------------------------------------------------------------

void test_tracker_determinism_and_bounds() {
    GeometryTrackerConfig cfg;
    cfg.max_samples = 8;
    cfg.max_dims = 16;
    cfg.top_k = 4;
    GeometryTracker t1(cfg);
    GeometryTracker t2(cfg);
    CHECK(t1.config_status() == GeometryStatus::Ok);

    const std::vector<float> rows = make_lowrank(20, 16, 3, {1.0, 0.5, 0.2});
    for (uint32_t i = 0; i < 20; ++i) {
        CHECK(t1.add_row(rows.data() + static_cast<size_t>(i) * 16, 16) == GeometryStatus::Ok);
        CHECK(t2.add_row(rows.data() + static_cast<size_t>(i) * 16, 16) == GeometryStatus::Ok);
    }
    CHECK(t1.rows_seen() == 20);
    CHECK_MSG(t1.rows_stored() == 8, "ring bounded by max_samples");
    const uint64_t bound = static_cast<uint64_t>(cfg.max_samples) * cfg.max_dims * sizeof(float) +
                           static_cast<uint64_t>(cfg.max_dims) * cfg.max_dims * sizeof(double) +
                           static_cast<uint64_t>(cfg.max_dims) * sizeof(double);
    CHECK_MSG(t1.memory_bytes() <= bound, "memory bounded by config");

    GeometrySpectralSummary s1, s2;
    CHECK(t1.summary(s1) == GeometryStatus::Ok);
    CHECK(t2.summary(s2) == GeometryStatus::Ok);
    CHECK_MSG(s1.rank == s2.rank && s1.stable_rank == s2.stable_rank &&
              s1.effective_rank == s2.effective_rank &&
              s1.top_energy_fractions == s2.top_energy_fractions,
              "same order -> identical summary");

    std::vector<float> b1, b2;
    CHECK(t1.basis(3, b1) == GeometryStatus::Ok);
    CHECK(t2.basis(3, b2) == GeometryStatus::Ok);
    CHECK_MSG(b1 == b2, "same order -> identical basis");

    // Basis rows are orthonormal.
    const uint32_t k = static_cast<uint32_t>(b1.size()) / 16;
    CHECK(k == 3);
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            const double g = dot(
                    std::vector<float>(b1.begin() + static_cast<size_t>(i) * 16,
                                       b1.begin() + static_cast<size_t>(i + 1) * 16),
                    std::vector<float>(b1.begin() + static_cast<size_t>(j) * 16,
                                       b1.begin() + static_cast<size_t>(j + 1) * 16));
            CHECK_MSG(approx(g, i == j ? 1.0 : 0.0, k == 0 ? 1.0 : 1e-6), "basis orthonormal");
        }
    }

    // Shuffled entries destroy the latent subspace (matched control).
    GeometryTracker t3(cfg);
    const std::vector<float> shuffled_rows = shuffle_copy(rows);
    for (uint32_t i = 0; i < 20; ++i) {
        CHECK(t3.add_row(shuffled_rows.data() + static_cast<size_t>(i) * 16, 16) == GeometryStatus::Ok);
    }
    GeometrySpectralSummary s3;
    CHECK(t3.summary(s3) == GeometryStatus::Ok);
    CHECK_MSG(s3.rank > s1.rank, "shuffled stream destroys latent rank");

    GeometrySpectralSummary sk;
    CHECK(t1.sketch_summary(sk) == GeometryStatus::Ok);
    CHECK(std::isfinite(sk.effective_rank) && sk.effective_rank >= 1.0);

    t1.reset();
    CHECK(t1.rows_seen() == 0 && t1.rows_stored() == 0 && t1.dims() == 0);
    GeometrySpectralSummary empty;
    CHECK(t1.summary(empty) == GeometryStatus::EmptyInput);
    CHECK(t1.sketch_summary(empty) == GeometryStatus::EmptyInput);
}

void test_tracker_fail_closed() {
    GeometryTrackerConfig bad;
    bad.max_samples = 0;
    GeometryTracker t(bad);
    CHECK(t.config_status() == GeometryStatus::InvalidArgument);
    float row[4] = {1, 2, 3, 4};
    CHECK(t.add_row(row, 4) == GeometryStatus::InvalidArgument);

    GeometryTrackerConfig cfg;
    cfg.max_dims = 4;
    GeometryTracker ok(cfg);
    CHECK(ok.add_row(nullptr, 4) == GeometryStatus::InvalidArgument);
    CHECK(ok.add_row(row, 0) == GeometryStatus::EmptyInput);
    CHECK(ok.add_row(row, 4) == GeometryStatus::Ok);
    CHECK(ok.add_row(row, 3) == GeometryStatus::InvalidArgument);
    float nan_row[4] = {1, 2, 3, std::numeric_limits<float>::quiet_NaN()};
    CHECK(ok.add_row(nan_row, 4) == GeometryStatus::NonFiniteInput);
    CHECK_MSG(ok.rows_seen() == 1, "failed rows do not mutate the tracker");
    CHECK(ok.add_row(row, 8) == GeometryStatus::DimensionTooLarge);
}

// ---------------------------------------------------------------------------
// 3. Principal angles
// ---------------------------------------------------------------------------

void test_principal_angles() {
    constexpr uint32_t d = 3;
    const float a[6] = {
        1, 0, 0,
        0, 1, 0,
    };
    // Same plane: zero angles.
    PrincipalAngles same;
    CHECK(principal_angles(a, 2, a, 2, d, false, same) == GeometryStatus::Ok);
    CHECK(same.count == 2);
    CHECK_MSG(approx(same.angles_rad[0], 0.0, 1e-9) &&
              approx(same.angles_rad[1], 0.0, 1e-9), "identical subspaces");
    CHECK_MSG(approx(same.grassmann_distance, 0.0, 1e-9), "Grassmann identity");

    // Known rotation: plane spanned by e1 and (cos t e2 + sin t e3).
    const double theta = 0.3;
    const float b[6] = {
        1, 0, 0,
        0, static_cast<float>(std::cos(theta)), static_cast<float>(std::sin(theta)),
    };
    PrincipalAngles rot;
    CHECK(principal_angles(a, 2, b, 2, d, false, rot) == GeometryStatus::Ok);
    CHECK_MSG(approx(rot.angles_rad[0], 0.0, 1e-6), "shared direction angle 0");
    CHECK_MSG(approx(rot.angles_rad[1], theta, 1e-6), "known rotation angle");
    CHECK_MSG(approx(rot.grassmann_distance, theta, 1e-6), "Grassmann geodesic");

    // Raw non-orthonormal rows are orthonormalized to the same answer.
    const float a_raw[6] = {
        2, 0, 0,
        0, 3, 0,
    };
    PrincipalAngles rot_raw;
    CHECK(principal_angles(a_raw, 2, b, 2, d, true, rot_raw) == GeometryStatus::Ok);
    CHECK_MSG(approx(rot_raw.angles_rad[1], theta, 1e-6), "MGS raw basis");

    // Orthogonal 1D subspaces in R^2.
    const float e1[2] = {1, 0};
    const float e2[2] = {0, 1};
    PrincipalAngles ortho;
    CHECK(principal_angles(e1, 1, e2, 1, 2, false, ortho) == GeometryStatus::Ok);
    CHECK_MSG(approx(ortho.angles_rad[0], 3.14159265358979323846 / 2.0, 1e-9), "orthogonal angle");
    CHECK_MSG(approx(ortho.chordal_distance, 1.0, 1e-9), "chordal distance");

    // Rank-deficient raw basis fails closed.
    const float dep[6] = {
        1, 0, 0,
        1, 0, 0,
    };
    PrincipalAngles bad;
    CHECK(principal_angles(dep, 2, a, 2, d, true, bad) == GeometryStatus::Degenerate);
    CHECK(bad.count == 0);

    float nan_a[3] = {1, 0, std::numeric_limits<float>::quiet_NaN()};
    CHECK(principal_angles(nan_a, 1, e1, 1, 3, false, bad) == GeometryStatus::NonFiniteInput);
}

// ---------------------------------------------------------------------------
// 4. Bivector coupling
// ---------------------------------------------------------------------------

void test_bivector() {
    constexpr uint32_t k = 12;
    std::vector<float> skew(static_cast<size_t>(k) * k, 0.0f);
    double expected_skew_sq = 0.0;
    uint32_t dominant = 0;
    double dominant_val = 0.0;
    uint32_t plane = 0;
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = i + 1; j < k; ++j) {
            const float v = static_cast<float>(0.01 * (i + 1) * (j + 1));
            skew[static_cast<size_t>(i) * k + j] = v;
            skew[static_cast<size_t>(j) * k + i] = -v;
            expected_skew_sq += 2.0 * v * v;
            if (v * v > dominant_val) {
                dominant_val = v * v;
                dominant = plane;
            }
            ++plane;
        }
    }
    BivectorCoupling c;
    CHECK(bivector_coupling(skew.data(), k, kMaxBivectorPlanes, c) == GeometryStatus::Ok);
    CHECK_MSG(c.plane_count == 66, "C(12,2) = 66 planes");
    CHECK_MSG(approx(c.symmetric_norm, 0.0, 1e-12), "skew has zero symmetric part");
    CHECK_MSG(approx(c.skew_norm * c.skew_norm, expected_skew_sq, 1e-9), "skew norm");
    CHECK_MSG(approx(c.skew_fraction, 1.0, 1e-12), "skew fraction");
    CHECK_MSG(approx(c.symmetry_ratio, 0.0, 1e-12), "antisymmetry ratio");
    double plane_sum = 0.0;
    for (double e : c.plane_energies) plane_sum += e;
    CHECK_MSG(approx(plane_sum, expected_skew_sq, 1e-9), "plane energies sum to skew norm^2");
    CHECK(c.dominant_plane == dominant);
    CHECK(c.plane_pairs[0] == 0 && c.plane_pairs[1] == 1);
    CHECK(c.plane_pairs[2 * 65] == 10 && c.plane_pairs[2 * 65 + 1] == 11);

    // Symmetric operator: zero bivector.
    std::vector<float> sym(static_cast<size_t>(k) * k);
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            sym[static_cast<size_t>(i) * k + j] = static_cast<float>(i + j + 1);
        }
    }
    BivectorCoupling cs;
    CHECK(bivector_coupling(sym.data(), k, kMaxBivectorPlanes, cs) == GeometryStatus::Ok);
    CHECK_MSG(approx(cs.skew_norm, 0.0, 1e-12), "symmetric has zero skew norm");
    CHECK_MSG(approx(cs.symmetry_ratio, 1.0, 1e-12), "symmetric ratio 1");
    for (double e : cs.plane_energies) {
        CHECK_MSG(approx(e, 0.0, 1e-12), "symmetric plane energy 0");
    }

    // A and A^T have the same bivector part.
    std::vector<float> trans(static_cast<size_t>(k) * k);
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            trans[static_cast<size_t>(i) * k + j] = skew[static_cast<size_t>(j) * k + i];
        }
    }
    BivectorCoupling ct;
    CHECK(bivector_coupling(trans.data(), k, kMaxBivectorPlanes, ct) == GeometryStatus::Ok);
    CHECK(ct.plane_energies == c.plane_energies);

    // Plane cap.
    BivectorCoupling capped;
    CHECK(bivector_coupling(skew.data(), k, 10, capped) == GeometryStatus::Ok);
    CHECK(capped.plane_count == 10 && capped.plane_energies.size() == 10);

    // Fail closed.
    BivectorCoupling bad;
    CHECK(bivector_coupling(skew.data(), 1, 10, bad) == GeometryStatus::InvalidArgument);
    skew[0] = std::numeric_limits<float>::infinity();
    CHECK(bivector_coupling(skew.data(), k, 10, bad) == GeometryStatus::NonFiniteInput);
}

// ---------------------------------------------------------------------------
// 5. Procrustes transport / holonomy
// ---------------------------------------------------------------------------

std::vector<float> rotation_basis(double theta, uint32_t dims) {
    std::vector<float> b(static_cast<size_t>(2) * dims, 0.0f);
    b[0] = static_cast<float>(std::cos(theta));
    b[1] = static_cast<float>(std::sin(theta));
    b[static_cast<size_t>(dims)] = static_cast<float>(-std::sin(theta));
    b[static_cast<size_t>(dims) + 1] = static_cast<float>(std::cos(theta));
    return b;
}

void test_holonomy() {
    constexpr uint32_t dims = 3;
    constexpr uint32_t k = 2;
    const double theta = 0.25;

    ProcrustesTransport tr;
    std::vector<float> b0 = rotation_basis(0.0, dims);
    std::vector<float> b1 = rotation_basis(theta, dims);
    CHECK(procrustes_transport(b0.data(), b1.data(), k, dims, tr) == GeometryStatus::Ok);
    CHECK_MSG(approx(tr.residual_frobenius, 0.0, 1e-6), "Procrustes exact rotation residual");
    CHECK_MSG(approx(tr.angle_rad, theta, 1e-6), "Procrustes known rotation angle");

    // Identity path: zero holonomy.
    std::vector<float> identity_path = b0;
    identity_path.insert(identity_path.end(), b0.begin(), b0.end());
    identity_path.insert(identity_path.end(), b0.begin(), b0.end());
    HolonomySummary h_id;
    CHECK(layer_holonomy(identity_path.data(), 3, k, dims, false, h_id) == GeometryStatus::Ok);
    CHECK_MSG(approx(h_id.holonomy_frobenius, 0.0, 1e-9), "identity holonomy Frobenius");
    CHECK_MSG(approx(h_id.holonomy_angle_rad, 0.0, 1e-9), "identity holonomy angle");
    CHECK_MSG(approx(h_id.closure_residual, 0.0, 1e-6), "identity closure");

    // Open chain B0 -> B(theta) -> B(2 theta): composed rotation 2 theta.
    std::vector<float> open_path = b0;
    const std::vector<float> b2 = rotation_basis(2.0 * theta, dims);
    open_path.insert(open_path.end(), b1.begin(), b1.end());
    open_path.insert(open_path.end(), b2.begin(), b2.end());
    HolonomySummary h_open;
    CHECK(layer_holonomy(open_path.data(), 3, k, dims, false, h_open) == GeometryStatus::Ok);
    CHECK_MSG(approx(h_open.holonomy_angle_rad, 2.0 * theta, 1e-6), "open chain angle");
    CHECK_MSG(approx(h_open.closure_residual, 0.0, 1e-6), "open chain closure");

    // Consistent closed loop: B0 -> B(theta) -> B(2 theta) -> B0.
    std::vector<float> loop = open_path;
    loop.insert(loop.end(), b0.begin(), b0.end());
    HolonomySummary h_loop;
    CHECK(layer_holonomy(loop.data(), 4, k, dims, true, h_loop) == GeometryStatus::Ok);
    CHECK_MSG(approx(h_loop.holonomy_frobenius, 0.0, 1e-6), "consistent loop holonomy");
    CHECK_MSG(approx(h_loop.holonomy_angle_rad, 0.0, 1e-6), "consistent loop angle");

    // Genuine Grassmann loop: span(e1,e2) -> span(e1,e3) -> span(e2,e3) -> back.
    // The Procrustes connection does not telescope when the subspaces differ.
    const float plane_path[3 * 2 * 3] = {
        1, 0, 0,  0, 1, 0,
        1, 0, 0,  0, 0, 1,
        0, 1, 0,  0, 0, 1,
    };
    HolonomySummary h_tri;
    CHECK(layer_holonomy(plane_path, 3, k, dims, true, h_tri) == GeometryStatus::Ok);
    CHECK_MSG(approx(h_tri.holonomy_frobenius, 2.0, 1e-6), "Grassmann triangle holonomy Frobenius");
    CHECK_MSG(approx(h_tri.holonomy_angle_rad, 3.14159265358979323846 / 2.0, 1e-6),
              "Grassmann triangle holonomy angle");

    // Fail closed.
    HolonomySummary bad;
    CHECK(layer_holonomy(nullptr, 3, k, dims, false, bad) == GeometryStatus::InvalidArgument);
    std::vector<float> nan_path = open_path;
    nan_path[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(layer_holonomy(nan_path.data(), 3, k, dims, false, bad) == GeometryStatus::NonFiniteInput);
}

// ---------------------------------------------------------------------------
// 6. Active vs gauge DOF
// ---------------------------------------------------------------------------

void test_active_gauge() {
    constexpr uint32_t n = 24;
    constexpr uint32_t d = 6;
    constexpr uint32_t m = 2;
    // Readout rows e1, e2.
    float w[m * d] = {
        1, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0,
    };
    GeometrySpectralConfig cfg;
    cfg.center = true;
    cfg.top_k = 4;

    // X fully inside the readout row space.
    std::vector<float> x_active(static_cast<size_t>(n) * d, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        x_active[static_cast<size_t>(i) * d + 0] = next_val(-1.0f, 1.0f);
        x_active[static_cast<size_t>(i) * d + 1] = next_val(-1.0f, 1.0f);
    }
    ActiveGaugeDof g_active;
    CHECK(active_vs_gauge_dof(x_active.data(), n, d, w, m, cfg, g_active) == GeometryStatus::Ok);
    CHECK(g_active.readout_rank == 2);
    CHECK_MSG(approx(g_active.active_fraction, 1.0, 1e-9), "in-span is fully active");
    CHECK_MSG(approx(g_active.gauge_fraction, 0.0, 1e-9), "in-span has zero gauge");

    // X fully in the orthogonal complement.
    std::vector<float> x_gauge(static_cast<size_t>(n) * d, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 2; j < d; ++j) {
            x_gauge[static_cast<size_t>(i) * d + j] = next_val(-1.0f, 1.0f);
        }
    }
    ActiveGaugeDof g_gauge;
    CHECK(active_vs_gauge_dof(x_gauge.data(), n, d, w, m, cfg, g_gauge) == GeometryStatus::Ok);
    CHECK_MSG(approx(g_gauge.active_fraction, 0.0, 1e-9), "orthogonal is fully gauge");
    CHECK_MSG(approx(g_gauge.gauge_fraction, 1.0, 1e-9), "orthogonal gauge fraction");

    // Mixed data: both fractions strictly between 0 and 1.
    std::vector<float> x_mix = x_active;
    for (size_t i = 0; i < x_mix.size(); ++i) {
        x_mix[i] += x_gauge[i];
    }
    ActiveGaugeDof g_mix;
    CHECK(active_vs_gauge_dof(x_mix.data(), n, d, w, m, cfg, g_mix) == GeometryStatus::Ok);
    CHECK(g_mix.active_fraction > 0.1 && g_mix.active_fraction < 0.9);
    CHECK_MSG(approx(g_mix.active_fraction + g_mix.gauge_fraction, 1.0, 1e-9),
              "fractions partition variance");

    // Duplicate readout row reduces the readout rank.
    float w_dup[2 * d] = {
        1, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 0, 0,
    };
    ActiveGaugeDof g_dup;
    CHECK(active_vs_gauge_dof(x_active.data(), n, d, w_dup, 2, cfg, g_dup) == GeometryStatus::Ok);
    CHECK_MSG(g_dup.readout_rank == 1, "duplicate readout row drops rank");

    // Fail closed.
    ActiveGaugeDof bad;
    CHECK(active_vs_gauge_dof(nullptr, n, d, w, m, cfg, bad) == GeometryStatus::InvalidArgument);
    CHECK(active_vs_gauge_dof(x_active.data(), 0, d, w, m, cfg, bad) == GeometryStatus::EmptyInput);
    CHECK(active_vs_gauge_dof(x_active.data(), n, d, nullptr, m, cfg, bad) == GeometryStatus::InvalidArgument);
    std::vector<float> nan_x = x_active;
    nan_x[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(active_vs_gauge_dof(nan_x.data(), n, d, w, m, cfg, bad) == GeometryStatus::NonFiniteInput);
}

// ---------------------------------------------------------------------------
// 7. Rank recommendation
// ---------------------------------------------------------------------------

void test_rank_recommendation() {
    const double spectrum[3] = {1.0, 0.5, 0.1};
    const double total = 1.0 + 0.25 + 0.01;

    RankRecommendation rec;
    CHECK(recommend_rank_from_spectrum(spectrum, 3, 0.5, 8, rec) == GeometryStatus::Ok);
    CHECK_MSG(rec.rank == 1, "loose bound -> rank 1");
    CHECK(rec.feasible);
    CHECK_MSG(rec.discarded_energy_ratio <= 0.25 + 1e-12, "discarded within bound");

    CHECK(recommend_rank_from_spectrum(spectrum, 3, 0.4, 8, rec) == GeometryStatus::Ok);
    CHECK_MSG(rec.rank == 2, "medium bound -> rank 2");
    CHECK_MSG(approx(rec.discarded_energy_ratio, 0.01 / total, 1e-12), "rank-2 discarded");

    CHECK(recommend_rank_from_spectrum(spectrum, 3, 0.05, 8, rec) == GeometryStatus::Ok);
    CHECK_MSG(rec.rank == 3, "tight bound -> rank 3");

    CHECK(recommend_rank_from_spectrum(spectrum, 3, 0.05, 2, rec) ==
          GeometryStatus::RankUnachievable);
    CHECK_MSG(rec.rank == 0 && !rec.feasible, "impossible under cap -> typed failure");

    // Bound invariant on a longer spectrum.
    const double longer[6] = {1.0, 0.9, 0.6, 0.3, 0.1, 0.05};
    double sum = 0.0;
    for (double v : longer) sum += v * v;
    double prev_rank = 0.0;
    for (double err : {0.7, 0.5, 0.3, 0.1, 0.01}) {
        const GeometryStatus st = recommend_rank_from_spectrum(longer, 6, err, 6, rec);
        CHECK(st == GeometryStatus::Ok);
        CHECK_MSG(rec.rank >= prev_rank, "rank is monotone as the bound tightens");
        prev_rank = rec.rank;
        double retained = 0.0;
        for (uint32_t i = 0; i < rec.rank; ++i) retained += longer[i] * longer[i];
        CHECK_MSG(1.0 - retained / sum <= err * err + 1e-12, "returned rank meets bound");
        if (rec.rank > 1) {
            double prev = 0.0;
            for (uint32_t i = 0; i + 1 < rec.rank; ++i) prev += longer[i] * longer[i];
            CHECK_MSG(1.0 - prev / sum > err * err, "rank is minimal");
        }
    }

    // Top-fraction overload: tail unknown unless the prefix certifies the bound.
    const double fractions[2] = {0.7, 0.2};
    CHECK(recommend_rank_from_fractions(fractions, 2, 0.35, 4, rec) == GeometryStatus::Ok);
    CHECK_MSG(rec.rank == 2, "prefix certifies bound");
    CHECK_MSG(recommend_rank_from_fractions(fractions, 2, 0.2, 4, rec) ==
              GeometryStatus::RankUnachievable, "unknown tail fails closed");
    CHECK(rec.tail_unknown && rec.rank == 0);

    // Matched control pins rank to 1 even when the full recommendation is 3.
    RankRecommendation control;
    CHECK(recommend_rank_matched_control(spectrum, 3, 0.05, control) == GeometryStatus::Ok);
    CHECK_MSG(control.rank == 1 && control.matched_control, "control rank is 1");
    CHECK_MSG(!control.feasible, "rank-1 control violates the tight bound");
    CHECK_MSG(approx(control.discarded_energy_ratio, 0.26 / total, 1e-12), "control discarded");

    // Fail closed.
    RankRecommendation bad;
    const double nan_spectrum[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
    CHECK(recommend_rank_from_spectrum(nan_spectrum, 2, 0.1, 2, bad) == GeometryStatus::NonFiniteInput);
    CHECK(recommend_rank_from_spectrum(spectrum, 3, -0.1, 2, bad) == GeometryStatus::InvalidArgument);
    const double zeros[2] = {0.0, 0.0};
    CHECK(recommend_rank_from_spectrum(zeros, 2, 0.1, 2, bad) == GeometryStatus::RankUnachievable);
}

void test_status_strings() {
    CHECK(std::strcmp(geometry_execution_class(), "CLASSICAL-NUMERICAL-LA:jacobi-gram") == 0);
    CHECK(std::strcmp(geometry_status_reason(GeometryStatus::Ok), "OK") == 0);
    CHECK(std::strcmp(geometry_status_reason(GeometryStatus::NonFiniteInput),
                      "NODATA:non-finite-input") == 0);
    CHECK(std::strcmp(geometry_status_reason(GeometryStatus::RankUnachievable),
                      "NODATA:rank-unachievable") == 0);
    CHECK(std::strcmp(geometry_status_reason(GeometryStatus::Disabled),
                      "NODATA:geometry-wiring-disabled") == 0);
    CHECK(std::strcmp(retrieval_control_name(RetrievalControl::None), "none") == 0);
    CHECK(std::strcmp(retrieval_control_name(RetrievalControl::ShuffleBasis),
                      "shuffle-basis") == 0);
    CHECK(std::strcmp(retrieval_control_name(RetrievalControl::NoInfo), "no-info") == 0);
}

// ---------------------------------------------------------------------------
// 8. Additional edge coverage (additive; no new ABI symbols)
// ---------------------------------------------------------------------------

void test_principal_angles_gauge_and_edges() {
    constexpr uint32_t dims = 2;
    const float e12[4] = {1, 0, 0, 1};
    // Same subspace, rotated orthonormal basis: gauge invariant -> zero angles.
    const double phi = 0.6;
    const float rotated[4] = {
        static_cast<float>(std::cos(phi)),  static_cast<float>(-std::sin(phi)),
        static_cast<float>(std::sin(phi)),  static_cast<float>(std::cos(phi)),
    };
    PrincipalAngles gauge;
    CHECK(principal_angles(e12, 2, rotated, 2, dims, false, gauge) == GeometryStatus::Ok);
    CHECK_MSG(approx(gauge.angles_rad[0], 0.0, 1e-6) &&
              approx(gauge.angles_rad[1], 0.0, 1e-6), "basis gauge -> zero angles");

    // Unequal counts: count == min(a_count, b_count).
    const float three[3 * 4] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
    };
    PrincipalAngles asym;
    // dims == 4 requires each row to be 4 floats; use the first two rows of
    // `three` (equivalent to e1/e2 embedded in 4-D) instead of the 2-D `e12`.
    CHECK(principal_angles(three, 3, three, 2, 4, false, asym) == GeometryStatus::Ok);
    CHECK_MSG(asym.count == 2, "min(a_count, b_count) angles");
    CHECK(asym.angles_rad.size() == 2 && asym.cosines.size() == 2);

    // Raw non-orthonormal rows orthonormalize to the same answer.
    const float raw[4] = {3, 0, 0, 2};
    const double theta = 0.35;
    const float rotated1d[2] = {
        static_cast<float>(std::cos(theta)), static_cast<float>(std::sin(theta)),
    };
    const float e1[2] = {1, 0};
    PrincipalAngles raw_pa, orth_pa;
    CHECK(principal_angles(raw, 1, rotated1d, 1, 2, true, raw_pa) == GeometryStatus::Ok);
    CHECK(principal_angles(e1, 1, rotated1d, 1, 2, false, orth_pa) == GeometryStatus::Ok);
    CHECK_MSG(approx(raw_pa.angles_rad[0], orth_pa.angles_rad[0], 1e-6),
              "raw rows orthonormalize to the same angle");

    // NaN fails closed and resets the output.
    float nan_a[2] = {1, std::numeric_limits<float>::quiet_NaN()};
    PrincipalAngles bad;
    bad.count = 7;
    CHECK(principal_angles(nan_a, 1, e1, 1, 2, false, bad) == GeometryStatus::NonFiniteInput);
    CHECK(bad.count == 0 && bad.angles_rad.empty());
}

void test_bivector_edges() {
    // k=2 minimal: one plane with pair (0,1) and energy 2*S_01^2.
    const float a[4] = {0, 2, -2, 0};
    BivectorCoupling c;
    CHECK(bivector_coupling(a, 2, kMaxBivectorPlanes, c) == GeometryStatus::Ok);
    CHECK_MSG(c.plane_count == 1, "C(2,2) = 1 plane");
    CHECK_MSG(approx(c.plane_energies[0], 8.0, 1e-12), "plane energy 2*S^2");
    CHECK(c.plane_pairs.size() == 2 && c.plane_pairs[0] == 0 && c.plane_pairs[1] == 1);

    // A^T has the same bivector energies; symmetric part is unchanged.
    const float at[4] = {0, -2, 2, 0};
    BivectorCoupling ct;
    CHECK(bivector_coupling(at, 2, kMaxBivectorPlanes, ct) == GeometryStatus::Ok);
    CHECK_MSG(ct.plane_energies == c.plane_energies, "transpose preserves bivector");
    CHECK_MSG(approx(ct.symmetric_norm, c.symmetric_norm, 1e-12), "transpose preserves symmetric");

    // Cap keeps the first planes in upper-triangle order.
    std::vector<float> k3(9, 0.0f);
    k3[0 * 3 + 1] = 0.1f;
    k3[1 * 3 + 0] = -0.1f;
    k3[0 * 3 + 2] = 0.9f;
    k3[2 * 3 + 0] = -0.9f;
    BivectorCoupling capped;
    CHECK(bivector_coupling(k3.data(), 3, 1, capped) == GeometryStatus::Ok);
    CHECK(capped.plane_count == 1);
    CHECK(capped.plane_pairs[0] == 0 && capped.plane_pairs[1] == 1);
    CHECK_MSG(approx(capped.dominant_energy, 2.0 * 0.1f * 0.1f, 1e-12),
              "dominant among computed planes");

    // Non-finite input resets the output.
    std::vector<float> bad = k3;
    bad[4] = std::numeric_limits<float>::infinity();
    BivectorCoupling cbad;
    cbad.k = 9;
    CHECK(bivector_coupling(bad.data(), 3, 4, cbad) == GeometryStatus::NonFiniteInput);
    CHECK(cbad.k == 0 && cbad.plane_energies.empty());
}

void test_holonomy_edges() {
    constexpr uint32_t dims = 3;
    constexpr uint32_t k = 2;
    const std::vector<float> b0 = rotation_basis(0.0, dims);

    // Closed identity loop -> zero holonomy.
    std::vector<float> loop = b0;
    loop.insert(loop.end(), b0.begin(), b0.end());
    loop.insert(loop.end(), b0.begin(), b0.end());
    HolonomySummary h;
    CHECK(layer_holonomy(loop.data(), 3, k, dims, true, h) == GeometryStatus::Ok);
    CHECK_MSG(approx(h.holonomy_frobenius, 0.0, 1e-9), "closed identity loop");
    CHECK_MSG(approx(h.holonomy_angle_rad, 0.0, 1e-9), "closed identity angle");
    CHECK(h.steps == 3);

    // Single basis fails closed (no transition).
    HolonomySummary bad;
    CHECK(layer_holonomy(b0.data(), 1, k, dims, true, bad) == GeometryStatus::InvalidArgument);

    // Procrustes accepts raw (non-orthonormal) rows.
    std::vector<float> raw = b0;
    for (float & v : raw) v *= 3.0f;
    const double theta = 0.5;
    const std::vector<float> b_theta = rotation_basis(theta, dims);
    ProcrustesTransport raw_tr, orth_tr;
    CHECK(procrustes_transport(raw.data(), b_theta.data(), k, dims, raw_tr) == GeometryStatus::Ok);
    CHECK(procrustes_transport(b0.data(), b_theta.data(), k, dims, orth_tr) == GeometryStatus::Ok);
    CHECK_MSG(approx(raw_tr.angle_rad, orth_tr.angle_rad, 1e-6), "raw rows same angle");
    CHECK_MSG(approx(orth_tr.angle_rad, theta, 1e-6), "known rotation angle");

    // k = 1: a flip is pi, the identity is 0.
    const float e1[3] = {1, 0, 0};
    const float neg_e1[3] = {-1, 0, 0};
    ProcrustesTransport flip;
    CHECK(procrustes_transport(e1, neg_e1, 1, dims, flip) == GeometryStatus::Ok);
    CHECK_MSG(approx(flip.angle_rad, 3.14159265358979323846, 1e-9), "k=1 flip angle pi");
}

void test_active_gauge_edges() {
    constexpr uint32_t n = 16;
    constexpr uint32_t d = 4;
    GeometrySpectralConfig cfg;
    cfg.center = true;
    const std::vector<float> x = make_lowrank(n, d, 3, {1.0, 0.5, 0.2});

    // Zero readout rows -> rank 0 -> Degenerate.
    std::vector<float> w_zero(2 * d, 0.0f);
    ActiveGaugeDof g;
    CHECK(active_vs_gauge_dof(x.data(), n, d, w_zero.data(), 2, cfg, g) ==
          GeometryStatus::Degenerate);

    // More readout rows than ambient dims: rank saturates at d.
    std::vector<float> w_many(8 * d, 0.0f);
    for (uint32_t r = 0; r < 8; ++r) w_many[r * d + (r % d)] = 1.0f;
    CHECK(active_vs_gauge_dof(x.data(), n, d, w_many.data(), 8, cfg, g) ==
          GeometryStatus::Ok);
    CHECK_MSG(g.readout_rank == d, "readout rank saturates at d");
    CHECK_MSG(approx(g.active_fraction, 1.0, 1e-9), "full readout space is fully active");

    // NaN readout fails closed.
    std::vector<float> w_nan(2 * d, 0.0f);
    w_nan[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(active_vs_gauge_dof(x.data(), n, d, w_nan.data(), 2, cfg, g) ==
          GeometryStatus::NonFiniteInput);
}

void test_rank_recommendation_edges() {
    RankRecommendation rec;

    // Singleton spectrum: exact fit is feasible at rank 1 even for a zero bound.
    const double one[1] = {2.0};
    CHECK(recommend_rank_from_spectrum(one, 1, 0.0, 4, rec) == GeometryStatus::Ok);
    CHECK(rec.rank == 1 && rec.feasible);
    CHECK_MSG(approx(rec.retained_energy_ratio, 1.0, 1e-12), "singleton retains all");

    // Exact rank-1 spectrum with trailing zeros: zero bound achievable.
    const double exact[3] = {1.0, 0.0, 0.0};
    CHECK(recommend_rank_from_spectrum(exact, 3, 0.0, 3, rec) == GeometryStatus::Ok);
    CHECK(rec.rank == 1);

    // Cap above count is harmless.
    CHECK(recommend_rank_from_spectrum(exact, 3, 0.1, 99, rec) == GeometryStatus::Ok);
    CHECK(rec.cap == 99 && rec.rank == 1);

    // Matched control on a singleton is feasible.
    RankRecommendation control;
    CHECK(recommend_rank_matched_control(one, 1, 0.5, control) == GeometryStatus::Ok);
    CHECK(control.matched_control && control.rank == 1 && control.feasible);

    // Fractions: over-unity prefix is invalid, NaN is non-finite.
    const double over[2] = {0.7, 0.5};
    CHECK(recommend_rank_from_fractions(over, 2, 0.5, 2, rec) ==
          GeometryStatus::InvalidArgument);
    const double nan_f[2] = {0.5, std::numeric_limits<double>::quiet_NaN()};
    CHECK(recommend_rank_from_fractions(nan_f, 2, 0.5, 2, rec) ==
          GeometryStatus::NonFiniteInput);

    // Null inputs fail closed.
    CHECK(recommend_rank_from_spectrum(nullptr, 1, 0.1, 1, rec) ==
          GeometryStatus::InvalidArgument);
    CHECK(recommend_rank_matched_control(nullptr, 1, 0.1, control) ==
          GeometryStatus::InvalidArgument);
}

void test_tracker_edges() {
    GeometryTrackerConfig cfg;
    cfg.max_samples = 4;
    cfg.max_dims = 16;
    cfg.top_k = 2;
    cfg.ema_sketch = false;
    GeometryTracker t(cfg);
    const std::vector<float> rows = make_lowrank(6, 8, 2, {1.0, 0.5});
    for (uint32_t i = 0; i < 6; ++i) {
        CHECK(t.add_row(rows.data() + static_cast<size_t>(i) * 8, 8) == GeometryStatus::Ok);
    }
    GeometrySpectralSummary s;
    CHECK_MSG(t.sketch_summary(s) == GeometryStatus::EmptyInput, "sketch disabled");
    CHECK(t.summary(s) == GeometryStatus::Ok);

    // Basis argument bounds.
    std::vector<float> basis;
    CHECK(t.basis(0, basis) == GeometryStatus::InvalidArgument);
    CHECK(t.basis(kMaxTopK + 1, basis) == GeometryStatus::InvalidArgument);

    // reset clears the dim lock so a different width can be fed.
    t.reset();
    const std::vector<float> other = make_lowrank(5, 12, 2, {1.0, 0.5});
    for (uint32_t i = 0; i < 5; ++i) {
        CHECK(t.add_row(other.data() + static_cast<size_t>(i) * 12, 12) == GeometryStatus::Ok);
    }
    CHECK(t.dims() == 12);
}

// ---------------------------------------------------------------------------
// N3b: opt-in latent retrieval seam (disabled default, guards, controls)
// ---------------------------------------------------------------------------
struct SeamRng {
    uint64_t s;
    explicit SeamRng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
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
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    }
};

void test_retrieval_seam() {
    const double keys[12] = {1, 0, 0, 0,
                             0, 1, 0, 0,
                             0, 0, 1, 0};
    const double vals[12] = {1, 2, 3, 4,
                             -1, -2, -3, -4,
                             10, 20, 30, 40};
    const double q[4] = {0.9, 0.1, 0.05, 0.0};

    // Default OFF: typed NODATA and outputs cleared.
    LatentRetrievalConfig cfg;
    CHECK(!cfg.enabled);
    LatentRetrievalResult res;
    res.value = {99.0, 98.0};
    res.denoised_query = {7.0};
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, cfg, res) ==
          GeometryStatus::Disabled);
    CHECK(res.status == GeometryStatus::Disabled);
    CHECK(res.value.empty() && res.denoised_query.empty());
    CHECK(res.evaluations == 0 && res.selected_index == 0);
    CHECK_MSG(std::string(geometry_status_reason(GeometryStatus::Disabled)) ==
                      "NODATA:geometry-wiring-disabled",
              "disabled reason is typed");

    // Input and config guards fail closed.
    cfg.enabled = true;
    cfg.basis_rank = 2;
    LatentRetrievalResult g;
    CHECK(retrieve_latent_value(nullptr, vals, 3, 4, q, cfg, g) ==
          GeometryStatus::InvalidArgument);
    CHECK(retrieve_latent_value(keys, nullptr, 3, 4, q, cfg, g) ==
          GeometryStatus::InvalidArgument);
    CHECK(retrieve_latent_value(keys, vals, 3, 4, nullptr, cfg, g) ==
          GeometryStatus::InvalidArgument);
    CHECK(retrieve_latent_value(keys, vals, 0, 4, q, cfg, g) ==
          GeometryStatus::EmptyInput);
    CHECK(retrieve_latent_value(keys, vals, 3, 0, q, cfg, g) ==
          GeometryStatus::EmptyInput);
    const double qnan[4] = {std::numeric_limits<double>::quiet_NaN(), 0, 0, 0};
    CHECK(retrieve_latent_value(keys, vals, 3, 4, qnan, cfg, g) ==
          GeometryStatus::NonFiniteInput);
    LatentRetrievalConfig bad = cfg;
    bad.basis_rank = 0;
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, bad, g) ==
          GeometryStatus::InvalidArgument);
    bad = cfg;
    bad.basis_rank = kMaxTopK + 1;
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, bad, g) ==
          GeometryStatus::InvalidArgument);
    bad = cfg;
    bad.control = static_cast<RetrievalControl>(99);
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, bad, g) ==
          GeometryStatus::InvalidArgument);

    // Enabled path: planted nearest key wins and returns its exact value.
    LatentRetrievalResult r1, r2;
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, cfg, r1) ==
          GeometryStatus::Ok);
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, cfg, r2) ==
          GeometryStatus::Ok);
    CHECK(r1.status == GeometryStatus::Ok);
    CHECK(r1.selected_index == 0);
    CHECK(r1.value.size() == 4);
    CHECK(r1.denoised_query.size() == 4);
    CHECK(r1.basis_rank >= 1 && r1.basis_rank <= 2);
    CHECK(r1.evaluations == 5);
    CHECK(!r1.control_applied);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(r1.value[i] == vals[i]);
        CHECK(r1.denoised_query[i] == r2.denoised_query[i]);
    }
    CHECK(r1.selected_index == r2.selected_index &&
          r1.best_cosine == r2.best_cosine &&
          r1.value == r2.value);

    // Matched controls are deterministic, flagged, and budget matched.
    LatentRetrievalConfig shuf = cfg;
    shuf.control = RetrievalControl::ShuffleBasis;
    shuf.control_seed = 0x1234ULL;
    LatentRetrievalResult s1, s2;
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, shuf, s1) ==
          GeometryStatus::Ok);
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, shuf, s2) ==
          GeometryStatus::Ok);
    CHECK(s1.control_applied);
    CHECK(s1.evaluations == r1.evaluations);
    CHECK(s1.value == s2.value && s1.denoised_query == s2.denoised_query);
    LatentRetrievalConfig noinfo = cfg;
    noinfo.control = RetrievalControl::NoInfo;
    noinfo.control_seed = 0x5678ULL;
    LatentRetrievalResult n1, n2;
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, noinfo, n1) ==
          GeometryStatus::Ok);
    CHECK(retrieve_latent_value(keys, vals, 3, 4, q, noinfo, n2) ==
          GeometryStatus::Ok);
    CHECK(n1.control_applied);
    CHECK(n1.selected_index == n2.selected_index &&
          n1.value == n2.value);

    // Small matched-control retrieval fixture: candidate recovers planted
    // values; no-information control is strictly weaker.
    uint32_t cand_success = 0;
    uint32_t noinfo_success = 0;
    for (uint64_t seed = 0; seed < 8; ++seed) {
        SeamRng r(seed * 0x9E3779B97F4A7C15ULL + 0xA24BAED4963EE407ULL);
        const uint32_t d = 8, K = 4;
        std::vector<double> fk(static_cast<size_t>(K) * d);
        std::vector<double> fv(static_cast<size_t>(K) * d);
        for (uint32_t i = 0; i < K; ++i) {
            double n = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                fk[static_cast<size_t>(i) * d + j] = r.normal();
                n += fk[static_cast<size_t>(i) * d + j] *
                     fk[static_cast<size_t>(i) * d + j];
            }
            n = std::sqrt(std::max(n, 1e-300));
            for (uint32_t j = 0; j < d; ++j) {
                fk[static_cast<size_t>(i) * d + j] /= n;
                fv[static_cast<size_t>(i) * d + j] = r.normal();
            }
        }
        const uint32_t target = static_cast<uint32_t>(seed % K);
        std::vector<double> qv(fk.begin() + static_cast<size_t>(target) * d,
                               fk.begin() + static_cast<size_t>(target + 1) * d);
        double qn = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            qv[j] += 0.10 * r.normal();
            qn += qv[j] * qv[j];
        }
        qn = std::sqrt(std::max(qn, 1e-300));
        for (double & x : qv) x /= qn;
        std::vector<double> tv(fv.begin() + static_cast<size_t>(target) * d,
                               fv.begin() + static_cast<size_t>(target + 1) * d);
        LatentRetrievalConfig fc;
        fc.enabled = true;
        fc.basis_rank = 4;
        fc.control_seed = seed * 0x12345ULL + 7ULL;
        LatentRetrievalResult out;
        if (retrieve_latent_value(fk.data(), fv.data(), K, d, qv.data(), fc, out) ==
            GeometryStatus::Ok) {
            double tn = 0.0, dn = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                const double e = out.value[j] - tv[j];
                dn += e * e;
                tn += tv[j] * tv[j];
            }
            if (std::sqrt(dn / std::max(tn, 1e-300)) <= 0.25) ++cand_success;
        }
        fc.control = RetrievalControl::NoInfo;
        if (retrieve_latent_value(fk.data(), fv.data(), K, d, qv.data(), fc, out) ==
            GeometryStatus::Ok) {
            double tn = 0.0, dn = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                const double e = out.value[j] - tv[j];
                dn += e * e;
                tn += tv[j] * tv[j];
            }
            if (std::sqrt(dn / std::max(tn, 1e-300)) <= 0.25) ++noinfo_success;
        }
    }
    CHECK_MSG(cand_success == 8, "seam retrieval recovers all 8 planted rows");
    CHECK_MSG(noinfo_success < cand_success,
              "no-information control is weaker than seam retrieval");
}

} // namespace

int main() {
    test_status_strings();
    test_spectral_exact_formulas();
    test_spectral_known_rank_and_manifolds();
    test_spectral_large_ambient();
    test_spectral_centering();
    test_spectral_fail_closed();
    test_spectral_cutwire_and_shuffle();

    test_tracker_determinism_and_bounds();
    test_tracker_fail_closed();

    test_principal_angles();
    test_bivector();
    test_holonomy();
    test_active_gauge();
    test_rank_recommendation();

    test_principal_angles_gauge_and_edges();
    test_bivector_edges();
    test_holonomy_edges();
    test_active_gauge_edges();
    test_rank_recommendation_edges();
    test_tracker_edges();
    test_retrieval_seam();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
