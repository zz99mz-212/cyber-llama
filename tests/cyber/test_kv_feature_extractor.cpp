// Standalone C++17 unit test for the clean-room deterministic KV feature
// extractor prototype (R275). Zero external test framework dependencies.
//
// SYNTHETIC fixtures only: every matrix, capture and attention vector below is
// generated in-process from deterministic PRNGs. No real captured KV is used
// and no real-model quality claim is made. The extractor is classical CPU code;
// nothing here claims a quantum algorithm, quantum speedup or hardware effect.

#include "cyber_llama/kv_feature_extractor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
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

using namespace cyber_llama::kvfeat;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uni() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
    double sym() { return 2.0 * uni() - 1.0; }
    double gauss() {
        double sum = 0.0;
        for (int i = 0; i < 12; ++i) sum += uni();
        return sum - 6.0;
    }
};

double vec_at(const KvFeatResult & r, KvFeatDim d) {
    return r.feature_vector[kv_feat_dim_index(d)];
}

double max_vec_diff(const KvFeatResult & a, const KvFeatResult & b) {
    double m = 0.0;
    for (size_t i = 0; i < kKvFeatVectorDim; ++i) {
        const double d = std::fabs(a.feature_vector[i] - b.feature_vector[i]);
        if (d > m) m = d;
    }
    return m;
}

double max_spectral_diff(const KvFeatResult & a, const KvFeatResult & b) {
    double m = 0.0;
    const size_t lim = static_cast<size_t>(KvFeatDim::OutlierChannelRatio);
    for (size_t i = 0; i < lim; ++i) {
        const double d = std::fabs(a.feature_vector[i] - b.feature_vector[i]);
        if (d > m) m = d;
    }
    return m;
}

bool vec_finite_bounded(const KvFeatResult & r) {
    for (double v : r.feature_vector) {
        if (!std::isfinite(v) || v < 0.0 || v > 1.0) return false;
    }
    return true;
}

KvFeatMatrix make_matrix(uint32_t rows, uint32_t cols, uint32_t heads,
                         uint32_t head_dim, const std::vector<double> & data) {
    KvFeatMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.heads = heads;
    m.head_dim = head_dim;
    m.data = data;
    return m;
}

KvFeatMatrix make_random_matrix(uint32_t rows, uint32_t cols, uint64_t seed,
                                double scale = 1.0, uint32_t heads = 1) {
    Rng rng(seed);
    std::vector<double> data(static_cast<size_t>(rows) * cols);
    for (double & v : data) v = rng.gauss() * scale;
    const uint32_t head_dim = (heads > 0) ? cols / heads : cols;
    return make_matrix(rows, cols, heads, head_dim, data);
}

KvFeatMatrix make_rank_matrix(uint32_t rows, uint32_t cols, uint32_t rank,
                              uint64_t seed) {
    Rng rng(seed);
    std::vector<double> a(static_cast<size_t>(rows) * rank);
    std::vector<double> b(static_cast<size_t>(rank) * cols);
    for (double & v : a) v = rng.gauss();
    for (double & v : b) v = rng.gauss();
    std::vector<double> data(static_cast<size_t>(rows) * cols, 0.0);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            double sum = 0.0;
            for (uint32_t k = 0; k < rank; ++k) {
                sum += a[static_cast<size_t>(i) * rank + k] *
                       b[static_cast<size_t>(k) * cols + j];
            }
            data[static_cast<size_t>(i) * cols + j] = sum;
        }
    }
    return make_matrix(rows, cols, 1, cols, data);
}

KvFeatMatrix scale_matrix(KvFeatMatrix m, double s) {
    for (double & v : m.data) v *= s;
    return m;
}

KvFeatMatrix permute_rows(const KvFeatMatrix & m, const std::vector<uint32_t> & perm) {
    KvFeatMatrix out = m;
    for (uint32_t i = 0; i < m.rows; ++i) {
        for (uint32_t j = 0; j < m.cols; ++j) {
            out.data[static_cast<size_t>(i) * m.cols + j] =
                    m.data[static_cast<size_t>(perm[i]) * m.cols + j];
        }
    }
    return out;
}

std::vector<double> make_orthogonal(uint32_t d, uint64_t seed) {
    Rng rng(seed);
    std::vector<double> q(static_cast<size_t>(d) * d, 0.0);
    for (double & v : q) v = rng.gauss();
    for (uint32_t j = 0; j < d; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t k = 0; k < j; ++k) {
                long double dot = 0.0L;
                for (uint32_t i = 0; i < d; ++i) {
                    dot += static_cast<long double>(q[static_cast<size_t>(i) * d + k]) *
                           static_cast<long double>(q[static_cast<size_t>(i) * d + j]);
                }
                const double c = static_cast<double>(dot);
                for (uint32_t i = 0; i < d; ++i) {
                    q[static_cast<size_t>(i) * d + j] -=
                            c * q[static_cast<size_t>(i) * d + k];
                }
            }
        }
        long double n2 = 0.0L;
        for (uint32_t i = 0; i < d; ++i) {
            const double v = q[static_cast<size_t>(i) * d + j];
            n2 += static_cast<long double>(v) * static_cast<long double>(v);
        }
        const double inv = 1.0 / std::sqrt(static_cast<double>(n2));
        for (uint32_t i = 0; i < d; ++i) q[static_cast<size_t>(i) * d + j] *= inv;
    }
    return q;
}

KvFeatMatrix rotate_matrix(const KvFeatMatrix & m, const std::vector<double> & q) {
    KvFeatMatrix out = m;
    const uint32_t d = m.cols;
    for (uint32_t i = 0; i < m.rows; ++i) {
        for (uint32_t j = 0; j < d; ++j) {
            long double acc = 0.0L;
            for (uint32_t k = 0; k < d; ++k) {
                acc += static_cast<long double>(m.data[static_cast<size_t>(i) * d + k]) *
                       static_cast<long double>(q[static_cast<size_t>(k) * d + j]);
            }
            out.data[static_cast<size_t>(i) * d + j] = static_cast<double>(acc);
        }
    }
    return out;
}

KvFeatCapture make_capture(uint32_t layers, uint32_t tokens, uint32_t heads,
                           uint32_t head_dim, uint64_t seed) {
    KvFeatCapture cap;
    cap.layers = layers;
    cap.tokens = tokens;
    cap.heads = heads;
    cap.head_dim = head_dim;
    cap.source_label = "SYNTHETIC";
    const uint32_t cols = heads * head_dim;
    for (uint32_t l = 0; l < layers; ++l) {
        cap.key.push_back(make_random_matrix(tokens, cols, seed + l * 17 + 1, 1.0, heads));
        cap.value.push_back(make_random_matrix(tokens, cols, seed + l * 17 + 2, 1.0, heads));
    }
    return cap;
}

std::string reason_of(KvFeatStatus st) {
    return std::string(kv_feat_status_reason(st));
}

// -----------------------------------------------------------------------------
// 1. Hashing, statuses, config guards
// -----------------------------------------------------------------------------

void test_hashes_status_config() {
    CHECK(std::string(kv_feat_sha256_hex("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(std::string(kv_feat_sha256_hex("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(kv_feat_fnv1a64_hex("hello") == "a430d84680aabd0b");
    CHECK(kv_feat_fnv1a64_hex("") == "cbf29ce484222325");
    CHECK(kv_feat_status_ok(KvFeatStatus::Ok));
    CHECK(kv_feat_status_is_nodata(KvFeatStatus::NoDataNonFinite));
    CHECK(kv_feat_status_is_red(KvFeatStatus::RedShaMismatch));
    CHECK(!kv_feat_status_is_red(KvFeatStatus::NoDataShape));
    CHECK(reason_of(KvFeatStatus::Ok) == "OK");
    CHECK(reason_of(KvFeatStatus::NoDataZeroVariance) == "NODATA:zero-variance");
    CHECK(reason_of(KvFeatStatus::RedChecksumMismatch) == "RED:checksum-mismatch");
    CHECK(std::string(kv_feat_execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(kv_feat_scope_note()).find("quantum") != std::string::npos);
    CHECK(kv_feat_dim_name(static_cast<size_t>(KvFeatDim::EffectiveRank)) ==
          std::string("effective_rank"));
    CHECK(kv_feat_dim_name(KvFeatDim::KvGrassmannDistance) ==
          std::string("kv_grassmann_distance"));

    KvFeatConfig cfg;
    std::string why;
    CHECK(kv_feat_config_valid(cfg, &why));
    KvFeatConfig bad = cfg;
    bad.top_k = 0;
    CHECK(!kv_feat_config_valid(bad, &why));
    CHECK(why == "NODATA:invalid-config");
    bad = cfg; bad.max_jacobi_dim = 4;
    CHECK(!kv_feat_config_valid(bad));
    bad = cfg; bad.outlier_sigma = 1.0;
    CHECK(!kv_feat_config_valid(bad));
    bad = cfg; bad.max_elements = 0;
    CHECK(!kv_feat_config_valid(bad));
    bad = cfg; bad.source_label = "ALIEN";
    CHECK(!kv_feat_config_valid(bad));
    bad = cfg; bad.sparsity_rel_eps = 0.5;
    CHECK(!kv_feat_config_valid(bad));
    bad = cfg; bad.numerical_rank_rel = std::numeric_limits<double>::quiet_NaN();
    CHECK(!kv_feat_config_valid(bad));
}

// -----------------------------------------------------------------------------
// 2. Input validation, guards, typed absence
// -----------------------------------------------------------------------------

void test_validation_guards() {
    KvFeatConfig cfg;
    std::string why;
    KvFeatResult r;

    // Empty / shape / non-finite / bounds.
    KvFeatMatrix empty;
    empty.heads = 1;
    empty.head_dim = 4;
    KvFeatStatus st = kv_feat_extract_matrix(empty, cfg, r, &why);
    CHECK(st == KvFeatStatus::NoDataEmpty);
    CHECK(r.reason == "NODATA:empty-input");
    CHECK(why == r.reason);
    CHECK(r.canonical_json.empty());
    CHECK(r.sha256.empty());

    KvFeatMatrix m = make_random_matrix(8, 8, 11);
    // Misdeclared head geometry.
    KvFeatMatrix bad = m;
    bad.heads = 3;
    bad.head_dim = 3; // 3*3 != 8
    st = kv_feat_extract_matrix(bad, cfg, r, &why);
    CHECK(st == KvFeatStatus::NoDataShape);
    CHECK(why == "NODATA:shape-mismatch");

    bad = m;
    bad.data.pop_back();
    st = kv_feat_extract_matrix(bad, cfg, r, &why);
    CHECK(st == KvFeatStatus::NoDataShape);

    bad = m;
    bad.data[13] = std::numeric_limits<double>::infinity();
    st = kv_feat_extract_matrix(bad, cfg, r, &why);
    CHECK(st == KvFeatStatus::NoDataNonFinite);
    CHECK(why == "NODATA:non-finite");

    bad = m;
    bad.data[7] = std::numeric_limits<double>::quiet_NaN();
    CHECK(kv_feat_extract_matrix(bad, cfg, r, &why) == KvFeatStatus::NoDataNonFinite);

    // Bounds on element count and explicit element limit.
    KvFeatConfig small = cfg;
    small.max_elements = 16;
    st = kv_feat_extract_matrix(m, small, r, &why);
    CHECK(st == KvFeatStatus::NoDataBounds);
    CHECK(why == "NODATA:bounds-exceeded");

    KvFeatMatrix huge;
    huge.rows = kKvFeatMaxRows + 1;
    huge.cols = 1;
    huge.heads = 1;
    huge.head_dim = 1;
    huge.data.assign(1, 1.0);
    CHECK(kv_feat_extract_matrix(huge, cfg, r, &why) == KvFeatStatus::NoDataBounds);

    // Zero variance (constant, zero, single row).
    KvFeatMatrix zm = make_matrix(8, 4, 1, 4, std::vector<double>(32, 3.0));
    st = kv_feat_extract_matrix(zm, cfg, r, &why);
    CHECK(st == KvFeatStatus::NoDataZeroVariance);
    CHECK(why == "NODATA:zero-variance");
    CHECK(r.status == KvFeatStatus::NoDataZeroVariance);

    KvFeatMatrix z0 = make_matrix(8, 4, 1, 4, std::vector<double>(32, 0.0));
    CHECK(kv_feat_extract_matrix(z0, cfg, r, &why) == KvFeatStatus::NoDataZeroVariance);

    KvFeatMatrix one = make_matrix(1, 4, 1, 4, {1.0, 2.0, 3.0, 4.0});
    CHECK(kv_feat_extract_matrix(one, cfg, r, &why) == KvFeatStatus::NoDataZeroVariance);

    // Invalid attention channels.
    KvFeatMatrix good = make_random_matrix(8, 4, 12);
    std::vector<double> attn(7, 1.0);
    CHECK(kv_feat_extract_matrix(good, cfg, attn, r, &why) ==
          KvFeatStatus::NoDataInvalidAttention);
    attn.assign(8, 1.0);
    attn[2] = -1.0;
    CHECK(kv_feat_extract_matrix(good, cfg, attn, r, &why) ==
          KvFeatStatus::NoDataInvalidAttention);
    attn.assign(8, 0.0);
    CHECK(kv_feat_extract_matrix(good, cfg, attn, r, &why) ==
          KvFeatStatus::NoDataInvalidAttention);
    attn.assign(8, 1.0);
    attn[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(kv_feat_extract_matrix(good, cfg, attn, r, &why) ==
          KvFeatStatus::NoDataInvalidAttention);

    // Invalid config propagates NODATA:invalid-config.
    KvFeatConfig badcfg = cfg;
    badcfg.top_k = 99;
    CHECK(kv_feat_extract_matrix(good, badcfg, r, &why) ==
          KvFeatStatus::NoDataInvalidConfig);
    CHECK(why == "NODATA:invalid-config");

    // Malformed manual result fails receipt verification closed.
    KvFeatResult empty_receipt;
    empty_receipt.status = KvFeatStatus::Ok;
    empty_receipt.reason = "OK";
    empty_receipt.source_label = "SYNTHETIC";
    CHECK(kv_feat_verify_result_receipt(empty_receipt, &why) ==
          KvFeatStatus::RedMalformedEnvelope);
}

// -----------------------------------------------------------------------------
// 3. Spectral features: rank-1, isotropic-ish, top-k, matched naive eigenvalues
// -----------------------------------------------------------------------------

void test_spectral_features_and_naive_baseline() {
    KvFeatConfig cfg;
    KvFeatResult r;
    std::string why;

    // Rank-1 block: effective rank ~ 1/m, entropy ~0, top-1 ~1.
    KvFeatMatrix rank1 = make_rank_matrix(16, 8, 1, 101);
    CHECK(kv_feat_extract_matrix(rank1, cfg, r, &why) == KvFeatStatus::Ok);
    CHECK(r.status == KvFeatStatus::Ok && r.reason == "OK");
    CHECK(r.source_label == "SYNTHETIC");
    CHECK(vec_finite_bounded(r));
    const auto & b = r.blocks.at(0);
    CHECK(b.normalized_eigenvalues.size() == 8);
    double sum_eig = 0.0;
    for (double v : b.normalized_eigenvalues) sum_eig += v;
    CHECK(std::fabs(sum_eig - 1.0) < 1e-10);
    CHECK(b.effective_rank < 0.20);   // ~1/8
    CHECK(b.effective_rank > 0.10);
    CHECK(b.spectral_entropy < 0.05);
    CHECK(b.top1_energy > 0.999);
    CHECK(b.participation_ratio < 0.20);
    CHECK(b.participation_ratio > 0.10);
    CHECK(b.stable_rank < 0.20);
    CHECK(b.top1_energy <= b.top2_energy + 1e-12);
    CHECK(b.top2_energy <= b.top4_energy + 1e-12);
    CHECK(b.top4_energy <= b.top8_energy + 1e-12);
    CHECK(b.top8_energy <= 1.0 + 1e-12);
    CHECK(vec_at(r, KvFeatDim::TopKEnergy) == vec_at(r, KvFeatDim::Top4Energy));
    CHECK(b.spectral_method == "jacobi-full");
    CHECK(!b.spectral_approximate);

    // Dense random block: high entropy / effective rank, lower top-1.
    KvFeatMatrix dense = make_random_matrix(64, 8, 202);
    CHECK(kv_feat_extract_matrix(dense, cfg, r, &why) == KvFeatStatus::Ok);
    CHECK(vec_finite_bounded(r));
    const auto & db = r.blocks.at(0);
    CHECK(db.effective_rank > 0.45);
    CHECK(db.participation_ratio > 0.35);
    CHECK(db.spectral_entropy > 0.60);
    CHECK(db.top1_energy < 0.75);
    CHECK(db.top1_energy <= db.top2_energy + 1e-12);
    CHECK(db.top2_energy <= db.top4_energy + 1e-12);
    CHECK(db.top4_energy <= db.top8_energy + 1e-12);
    CHECK(db.normalized_eigenvalues.size() == 8);

    // top_k configurable and monotonic.
    KvFeatConfig k2 = cfg;
    k2.top_k = 2;
    CHECK(kv_feat_extract_matrix(dense, k2, r, &why) == KvFeatStatus::Ok);
    CHECK(std::fabs(vec_at(r, KvFeatDim::TopKEnergy) -
                    vec_at(r, KvFeatDim::Top2Energy)) < 1e-12);
    k2.top_k = 16;
    CHECK(kv_feat_extract_matrix(dense, k2, r, &why) == KvFeatStatus::Ok);
    CHECK(vec_at(r, KvFeatDim::TopKEnergy) >= vec_at(r, KvFeatDim::Top8Energy) - 1e-12);
    CHECK(vec_at(r, KvFeatDim::TopKEnergy) <= 1.0 + 1e-12);
    k2.top_k = 1;
    CHECK(kv_feat_extract_matrix(dense, k2, r, &why) == KvFeatStatus::Ok);
    CHECK(std::fabs(vec_at(r, KvFeatDim::TopKEnergy) -
                    vec_at(r, KvFeatDim::Top1Energy)) < 1e-12);

    // Matched naive dense covariance eigenvalues (covariance path).
    std::vector<double> naive_eig;
    CHECK(kv_feat_naive_covariance_eigenvalues(rank1, cfg, naive_eig, &why) ==
          KvFeatStatus::Ok);
    CHECK(naive_eig.size() == 8);
    CHECK(kv_feat_extract_matrix(rank1, cfg, r, &why) == KvFeatStatus::Ok);
    const auto & nb = r.blocks.at(0);
    CHECK(nb.normalized_eigenvalues.size() == naive_eig.size());
    double max_eig_diff = 0.0;
    for (size_t i = 0; i < naive_eig.size(); ++i) {
        max_eig_diff = std::max(max_eig_diff, std::fabs(naive_eig[i] - nb.normalized_eigenvalues[i]));
    }
    CHECK_MSG(max_eig_diff < 1e-10, "extractor Jacobi spectrum must match naive baseline");
    // Naive-derived spectral metrics match extractor.
    double h_naive = 0.0;
    for (double v : naive_eig) {
        if (v > 0.0) h_naive -= v * std::log(v);
    }
    CHECK(std::fabs(nb.spectral_entropy - h_naive / std::log(8.0)) < 1e-10);
    CHECK(std::fabs(nb.effective_rank - std::exp(h_naive) / 8.0) < 1e-10);

    // Row-Gram path (rows-1 < cols) matches full naive spectrum's nonzero part.
    KvFeatMatrix short_m = make_random_matrix(5, 8, 303);
    std::vector<double> naive_short;
    CHECK(kv_feat_naive_covariance_eigenvalues(short_m, cfg, naive_short, &why) ==
          KvFeatStatus::Ok);
    CHECK(kv_feat_extract_matrix(short_m, cfg, r, &why) == KvFeatStatus::Ok);
    const auto & sb = r.blocks.at(0);
    CHECK(sb.spectral_method == "jacobi-row-gram");
    CHECK(sb.normalized_eigenvalues.size() == 4);
    double rg_diff = 0.0;
    for (size_t i = 0; i < 4; ++i) {
        rg_diff = std::max(rg_diff, std::fabs(sb.normalized_eigenvalues[i] - naive_short[i]));
    }
    CHECK(rg_diff < 1e-10);
    // Spectrum sorted descending.
    bool sorted = true;
    for (size_t i = 1; i < sb.normalized_eigenvalues.size(); ++i) {
        if (sb.normalized_eigenvalues[i] > sb.normalized_eigenvalues[i - 1] + 1e-12) sorted = false;
    }
    CHECK(sorted);

    // Bounded subspace iteration path (forced by max_jacobi_dim=8 on 12x12).
    KvFeatConfig approx_cfg = cfg;
    approx_cfg.max_jacobi_dim = 8;
    approx_cfg.power_iterations = 64;
    KvFeatMatrix medium = make_random_matrix(12, 12, 404);
    CHECK(kv_feat_extract_matrix(medium, approx_cfg, r, &why) == KvFeatStatus::Ok);
    const auto & ab = r.blocks.at(0);
    CHECK(ab.spectral_method == "subspace-iteration");
    CHECK(ab.spectral_approximate);
    CHECK(ab.normalized_eigenvalues.size() == 11);
    double asum = 0.0;
    for (double v : ab.normalized_eigenvalues) asum += v;
    CHECK(std::fabs(asum - 1.0) < 1e-9);
    CHECK(vec_finite_bounded(r));
    std::vector<double> naive_med;
    CHECK(kv_feat_naive_covariance_eigenvalues(medium, cfg, naive_med, &why) ==
          KvFeatStatus::Ok);
    CHECK(std::fabs(ab.top1_energy - naive_med[0]) < 0.06);
    // Repeated approximation path is deterministic.
    KvFeatResult r2;
    CHECK(kv_feat_extract_matrix(medium, approx_cfg, r2, &why) == KvFeatStatus::Ok);
    CHECK(r2.canonical_json == r.canonical_json);
    CHECK(r2.sha256 == r.sha256);

    // Determinism on exact path.
    KvFeatResult da, det_b;
    CHECK(kv_feat_extract_matrix(dense, cfg, da, &why) == KvFeatStatus::Ok);
    CHECK(kv_feat_extract_matrix(dense, cfg, det_b, &why) == KvFeatStatus::Ok);
    CHECK(da.canonical_json == det_b.canonical_json);
    CHECK(da.sha256 == det_b.sha256);
    CHECK(da.sha256.size() == 64);
    CHECK(kv_feat_verify_result_receipt(da, &why) == KvFeatStatus::Ok);
}

// -----------------------------------------------------------------------------
// 4. Statistical features: outliers, entropy/variance, zero/sparsity, dynamic range
// -----------------------------------------------------------------------------

void test_statistical_features() {
    KvFeatConfig cfg;
    KvFeatResult r;
    std::string why;

    // Sparse + heavy coordinate outlier fixture.
    const uint32_t rows = 32, cols = 4;
    Rng rng(505);
    std::vector<double> data(static_cast<size_t>(rows) * cols, 0.0);
    uint64_t zeros = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            double v = 0.0;
            if (rng.uni() < 0.55) {
                v = 0.0;
                ++zeros;
            } else {
                v = rng.gauss();
            }
            data[static_cast<size_t>(i) * cols + j] = v;
        }
    }
    data[0] = 50.0;
    data[1 * cols + 1] = -60.0;
    zeros = 0;
    for (double v : data) {
        if (v == 0.0) ++zeros;
    }
    KvFeatMatrix sparse = make_matrix(rows, cols, 1, cols, data);
    CHECK(kv_feat_extract_matrix(sparse, cfg, r, &why) == KvFeatStatus::Ok);
    CHECK(vec_finite_bounded(r));
    const auto & b = r.blocks.at(0);
    const double expected_zero = static_cast<double>(zeros) / static_cast<double>(rows * cols);
    CHECK(std::fabs(b.zero_ratio - expected_zero) < 1e-12);
    CHECK(b.sparsity_ratio >= b.zero_ratio - 1e-12);
    CHECK(b.outlier_coordinate_ratio > 0.0);
    CHECK(b.outlier_coordinate_ratio <= 1.0);
    CHECK(b.dynamic_range_rel > 0.0 && b.dynamic_range_rel < 1.0);
    CHECK(b.variance_cv >= 0.0 && b.variance_cv <= 1.0);
    CHECK(b.value_entropy > 0.0 && b.value_entropy <= 1.0);
    CHECK(b.dynamic_range > 100.0);
    CHECK(b.max_abs == 60.0);
    CHECK(b.mean_abs > 0.0);
    CHECK(b.rms > 0.0);
    CHECK(b.variance > 0.0);

    // Dense gaussian vs sparse coordinate outlier ratio.
    KvFeatMatrix dense = make_random_matrix(64, 4, 606);
    KvFeatResult rd;
    CHECK(kv_feat_extract_matrix(dense, cfg, rd, &why) == KvFeatStatus::Ok);
    CHECK(rd.blocks[0].outlier_coordinate_ratio < b.outlier_coordinate_ratio);

    // Outlier channel ratio: one channel magnified 100x.
    KvFeatMatrix ch = make_random_matrix(64, 8, 707);
    for (uint32_t i = 0; i < ch.rows; ++i) {
        ch.data[static_cast<size_t>(i) * ch.cols + 5] *= 100.0;
    }
    CHECK(kv_feat_extract_matrix(ch, cfg, r, &why) == KvFeatStatus::Ok);
    const double ch_ratio = r.blocks[0].outlier_channel_ratio;
    CHECK(ch_ratio >= 0.125 - 1e-12); // at least the 1/8 magnified channel
    CHECK(r.feature_vector[static_cast<size_t>(KvFeatDim::OutlierChannelRatio)] == ch_ratio);
    KvFeatResult rd2;
    CHECK(kv_feat_extract_matrix(dense, cfg, rd2, &why) == KvFeatStatus::Ok);
    CHECK(rd2.blocks[0].outlier_channel_ratio < ch_ratio);

    // Two-valued matrix: low histogram entropy yet nonzero variance.
    std::vector<double> two(64 * 4);
    for (uint32_t i = 0; i < 64; ++i) {
        for (uint32_t j = 0; j < 4; ++j) {
            two[static_cast<size_t>(i) * 4 + j] = ((i + j) % 2 == 0) ? -1.0 : 1.0;
        }
    }
    KvFeatMatrix two_m = make_matrix(64, 4, 1, 4, two);
    CHECK(kv_feat_extract_matrix(two_m, cfg, r, &why) == KvFeatStatus::Ok);
    const double h_two = r.blocks[0].value_entropy;
    CHECK(h_two > 0.0 && h_two < 0.5);
    CHECK(r.blocks[0].variance > 0.9);
    CHECK(r.blocks[0].dynamic_range == 2.0);
}

// -----------------------------------------------------------------------------
// 5. Attention / token position sensitivity
// -----------------------------------------------------------------------------

void test_attention_features() {
    KvFeatConfig cfg;
    KvFeatResult unif, peak, r;
    std::string why;
    KvFeatMatrix m = make_random_matrix(16, 4, 808);
    // Make token energies vary strongly.
    for (uint32_t i = 0; i < m.rows; ++i) {
        const double s = 1.0 + 0.5 * static_cast<double>(i);
        for (uint32_t j = 0; j < m.cols; ++j) {
            m.data[static_cast<size_t>(i) * m.cols + j] *= s;
        }
    }
    std::vector<double> uniform(m.rows, 1.0);
    std::vector<double> peaked(m.rows, 0.0);
    peaked[0] = 1.0;

    CHECK(kv_feat_extract_matrix(m, cfg, uniform, unif, &why) == KvFeatStatus::Ok);
    CHECK(kv_feat_extract_matrix(m, cfg, peaked, peak, &why) == KvFeatStatus::Ok);
    CHECK(vec_finite_bounded(unif) && vec_finite_bounded(peak));
    CHECK(unif.attention_available && peak.attention_available);
    CHECK(unif.blocks[0].attention_present);
    CHECK(std::fabs(unif.blocks[0].attention_sensitivity) < 1e-12);
    CHECK(std::fabs(unif.blocks[0].attention_entropy - 1.0) < 1e-10);
    CHECK(peak.blocks[0].attention_entropy < 0.05);
    CHECK(peak.blocks[0].attention_sensitivity > unif.blocks[0].attention_sensitivity + 0.5);
    CHECK(peak.blocks[0].attention_energy_tv > unif.blocks[0].attention_energy_tv);
    CHECK(unif.blocks[0].attention_energy_tv >= 0.0 &&
          unif.blocks[0].attention_energy_tv <= 1.0);
    CHECK(peak.blocks[0].attention_energy_tv <= 1.0);

    // Positive attention scaling is normalized away.
    std::vector<double> scaled = peaked;
    for (double & w : scaled) w *= 7.5;
    CHECK(kv_feat_extract_matrix(m, cfg, scaled, r, &why) == KvFeatStatus::Ok);
    CHECK(max_vec_diff(r, peak) < 1e-12);

    // Absent attention zeroes attention features and availability.
    KvFeatResult none;
    CHECK(kv_feat_extract_matrix(m, cfg, none, &why) == KvFeatStatus::Ok);
    CHECK(!none.attention_available);
    CHECK(none.blocks[0].attention_sensitivity == 0.0);
    CHECK(none.blocks[0].attention_entropy == 0.0);
    CHECK(none.blocks[0].attention_energy_tv == 0.0);

    // Row permutation with matching attention permutation is invariant.
    std::vector<uint32_t> perm(m.rows);
    for (uint32_t i = 0; i < m.rows; ++i) perm[i] = (i * 5 + 3) % m.rows;
    KvFeatMatrix pm = permute_rows(m, perm);
    std::vector<double> pattn(m.rows);
    for (uint32_t i = 0; i < m.rows; ++i) pattn[i] = peaked[perm[i]];
    CHECK(kv_feat_extract_matrix(pm, cfg, pattn, r, &why) == KvFeatStatus::Ok);
    CHECK(max_vec_diff(r, peak) < 1e-9);
}

// -----------------------------------------------------------------------------
// 6. Invariance: row order, scale, simultaneous rotation, batch/chunk order
// -----------------------------------------------------------------------------

void test_invariance() {
    KvFeatConfig cfg;
    std::string why;
    KvFeatMatrix base = make_random_matrix(32, 12, 909);
    KvFeatResult r0;
    CHECK(kv_feat_extract_matrix(base, cfg, r0, &why) == KvFeatStatus::Ok);
    CHECK(vec_finite_bounded(r0));

    // Row permutation.
    std::vector<uint32_t> perm(base.rows);
    for (uint32_t i = 0; i < base.rows; ++i) perm[i] = (i * 7 + 3) % base.rows;
    KvFeatMatrix perm_m = permute_rows(base, perm);
    KvFeatResult rp;
    CHECK(kv_feat_extract_matrix(perm_m, cfg, rp, &why) == KvFeatStatus::Ok);
    CHECK(max_vec_diff(r0, rp) < 1e-9);
    for (size_t i = 0; i < r0.blocks[0].normalized_eigenvalues.size(); ++i) {
        CHECK(std::fabs(r0.blocks[0].normalized_eigenvalues[i] -
                        rp.blocks[0].normalized_eigenvalues[i]) < 1e-9);
    }

    // Positive uniform scale: dimensionless vector invariant, diagnostics scale.
    for (double s : {1000.0, 0.001}) {
        KvFeatMatrix sm = scale_matrix(base, s);
        KvFeatResult rs;
        CHECK(kv_feat_extract_matrix(sm, cfg, rs, &why) == KvFeatStatus::Ok);
        CHECK(max_vec_diff(r0, rs) < 1e-9);
        CHECK(std::fabs(rs.rms / (r0.rms * s) - 1.0) < 1e-9);
        CHECK(std::fabs(rs.mean_abs / (r0.mean_abs * s) - 1.0) < 1e-9);
        CHECK(std::fabs(rs.variance / (r0.variance * s * s) - 1.0) < 1e-9);
        CHECK(std::fabs(rs.dynamic_range / (r0.dynamic_range * s) - 1.0) < 1e-9);
    }

    // Simultaneous orthogonal rotation: spectral, token-norm and (no-attention)
    // derivative features invariant; coordinate features allowed to move.
    std::vector<double> q = make_orthogonal(base.cols, 1111);
    KvFeatMatrix rot = rotate_matrix(base, q);
    KvFeatResult rr;
    CHECK(kv_feat_extract_matrix(rot, cfg, rr, &why) == KvFeatStatus::Ok);
    CHECK(vec_finite_bounded(rr));
    CHECK(max_spectral_diff(r0, rr) < 1e-8);
    CHECK(std::fabs(vec_at(r0, KvFeatDim::TokenNormCV) -
                    vec_at(rr, KvFeatDim::TokenNormCV)) < 1e-8);

    // Naive raw baseline is deliberately scale/rotation dependent.
    KvFeatNaiveBaseline nb0, nbs, nbr;
    CHECK(kv_feat_naive_baseline(base, nb0, &why) == KvFeatStatus::Ok);
    CHECK(kv_feat_naive_baseline(scale_matrix(base, 1000.0), nbs, &why) == KvFeatStatus::Ok);
    CHECK(kv_feat_naive_baseline(rot, nbr, &why) == KvFeatStatus::Ok);
    CHECK(std::fabs(nbs.raw_rms / nb0.raw_rms - 1000.0) < 1e-6);
    CHECK(std::fabs(nbs.raw_dynamic_range / nb0.raw_dynamic_range - 1000.0) < 1e-6);
    CHECK(std::fabs(nbs.raw_rms - nb0.raw_rms) > 100.0);
    CHECK(std::fabs(nbr.column_energy_share_top1 - nb0.column_energy_share_top1) > 1e-6);
    CHECK(max_spectral_diff(r0, rr) < 1e-8); // extractor unaffected by rotation

    // Batch / chunk order: chunked row subsets re-order to identical features
    // and prefix-batch features converge toward the full-sample features.
    KvFeatMatrix big = make_random_matrix(256, 8, 1212, 1.0);
    KvFeatResult rfull;
    CHECK(kv_feat_extract_matrix(big, cfg, rfull, &why) == KvFeatStatus::Ok);
    // Build row permutation from four contiguous batches consumed in reverse.
    std::vector<uint32_t> chunk_perm;
    chunk_perm.reserve(big.rows);
    for (uint32_t b = 0; b < 4; ++b) {
        const uint32_t lo = (3 - b) * 64;
        for (uint32_t i = 0; i < 64; ++i) chunk_perm.push_back(lo + i);
    }
    KvFeatResult rchunk;
    CHECK(kv_feat_extract_matrix(permute_rows(big, chunk_perm), cfg, rchunk, &why) ==
          KvFeatStatus::Ok);
    CHECK(max_vec_diff(rfull, rchunk) < 1e-9);

    auto prefix_dev = [&](uint32_t rows) {
        KvFeatMatrix p = big;
        p.rows = rows;
        p.data.resize(static_cast<size_t>(rows) * p.cols);
        KvFeatResult rp2;
        std::string w;
        if (kv_feat_extract_matrix(p, cfg, rp2, &w) != KvFeatStatus::Ok) return 1.0;
        return max_vec_diff(rfull, rp2);
    };
    const double d64 = prefix_dev(64);
    const double d128 = prefix_dev(128);
    const double d256 = prefix_dev(256);
    CHECK(d256 < 1e-12);
    CHECK(d64 < 0.35);
    CHECK(d128 < 0.35);
    CHECK(d128 <= d64 + 1e-9);
}

// -----------------------------------------------------------------------------
// 7. Capture-level features: K/V correlation, layer sharing, rotation
// -----------------------------------------------------------------------------

void test_capture_features_and_rotation() {
    KvFeatConfig cfg;
    std::string why;
    const uint32_t tokens = 32, cols = 16;

    // Identical K/V and identical layers -> perfect sharing/correlation.
    KvFeatMatrix k = make_random_matrix(tokens, cols, 1313, 1.0);
    KvFeatCapture same_layers;
    same_layers.layers = 2;
    same_layers.tokens = tokens;
    same_layers.heads = 1;
    same_layers.head_dim = cols;
    same_layers.source_label = "SYNTHETIC";
    same_layers.key = {k, k};
    same_layers.value = {k, k};
    KvFeatResult rs;
    CHECK(kv_feat_extract_capture(same_layers, cfg, rs, &why) == KvFeatStatus::Ok);
    CHECK(vec_finite_bounded(rs));
    CHECK(rs.blocks.size() == 4);
    CHECK(rs.kv_cross_available);
    CHECK(rs.layer_sharing_available);
    CHECK(vec_at(rs, KvFeatDim::KvCorrelation) > 0.999);
    CHECK(vec_at(rs, KvFeatDim::KvPrincipalOverlap) > 0.999);
    CHECK(vec_at(rs, KvFeatDim::KvPrincipalAngleMean) < 1e-3);
    CHECK(vec_at(rs, KvFeatDim::KvGrassmannDistance) < 1e-3);
    CHECK(vec_at(rs, KvFeatDim::LayerSharing) > 0.999);
    CHECK(rs.blocks[0].layer == 0 && rs.blocks[0].stream == KvFeatStream::Key);
    CHECK(rs.blocks[1].layer == 0 && rs.blocks[1].stream == KvFeatStream::Value);
    CHECK(rs.blocks[2].layer == 1 && rs.blocks[2].stream == KvFeatStream::Key);

    // Independent layers/streams -> lower sharing/correlation, nonzero angles.
    KvFeatCapture indep = make_capture(2, tokens, 1, cols, 1414);
    KvFeatResult ri;
    CHECK(kv_feat_extract_capture(indep, cfg, ri, &why) == KvFeatStatus::Ok);
    CHECK(ri.kv_cross_available && ri.layer_sharing_available);
    CHECK(vec_at(ri, KvFeatDim::KvCorrelation) < vec_at(rs, KvFeatDim::KvCorrelation) - 0.2);
    CHECK(vec_at(ri, KvFeatDim::LayerSharing) < vec_at(rs, KvFeatDim::LayerSharing) - 0.2);
    CHECK(vec_at(ri, KvFeatDim::KvGrassmannDistance) > 0.1);
    CHECK(vec_at(ri, KvFeatDim::KvPrincipalOverlap) <= 1.0);
    CHECK(vec_at(ri, KvFeatDim::KvPrincipalAngleMean) <= 1.0);

    // Scalar-multiplied V is perfectly correlated with K.
    KvFeatCapture scaled_v = make_capture(1, tokens, 1, cols, 1515);
    scaled_v.value[0] = scale_matrix(scaled_v.key[0], 3.25);
    KvFeatResult rsv;
    CHECK(kv_feat_extract_capture(scaled_v, cfg, rsv, &why) == KvFeatStatus::Ok);
    CHECK(vec_at(rsv, KvFeatDim::KvCorrelation) > 0.999);
    CHECK(vec_at(rsv, KvFeatDim::KvGrassmannDistance) < 1e-3);

    // Simultaneous orthogonal rotation of all matrices: spectral, subspace
    // overlap and token-norm features invariant; coordinate features may vary.
    std::vector<double> q = make_orthogonal(cols, 1616);
    KvFeatCapture rotated = indep;
    for (uint32_t l = 0; l < rotated.layers; ++l) {
        rotated.key[l] = rotate_matrix(rotated.key[l], q);
        rotated.value[l] = rotate_matrix(rotated.value[l], q);
    }
    KvFeatResult rrot;
    CHECK(kv_feat_extract_capture(rotated, cfg, rrot, &why) == KvFeatStatus::Ok);
    CHECK(vec_finite_bounded(rrot));
    for (size_t i = 0; i <= static_cast<size_t>(KvFeatDim::NumericalRank); ++i) {
        CHECK(std::fabs(ri.feature_vector[i] - rrot.feature_vector[i]) < 1e-7);
    }
    for (size_t i = static_cast<size_t>(KvFeatDim::LayerSharing);
         i < kKvFeatVectorDim; ++i) {
        CHECK(std::fabs(ri.feature_vector[i] - rrot.feature_vector[i]) < 1e-7);
    }
    CHECK(std::fabs(vec_at(ri, KvFeatDim::TokenNormCV) -
                    vec_at(rrot, KvFeatDim::TokenNormCV)) < 1e-7);

    // Attention capture features and availability.
    KvFeatCapture attn_cap = make_capture(2, tokens, 1, cols, 1717);
    attn_cap.attention.resize(2);
    for (uint32_t l = 0; l < 2; ++l) {
        attn_cap.attention[l].assign(tokens, 0.0);
        attn_cap.attention[l][0] = 1.0;
    }
    KvFeatResult ra;
    CHECK(kv_feat_extract_capture(attn_cap, cfg, ra, &why) == KvFeatStatus::Ok);
    CHECK(ra.attention_available);
    CHECK(ra.blocks[0].attention_entropy < 0.05);
    CHECK(vec_at(ra, KvFeatDim::AttentionSensitivity) > 0.0);

    // Row permutation of all layers including attention is invariant.
    KvFeatCapture perm_cap = attn_cap;
    std::vector<uint32_t> perm(tokens);
    for (uint32_t i = 0; i < tokens; ++i) perm[i] = (i * 9 + 1) % tokens;
    for (uint32_t l = 0; l < perm_cap.layers; ++l) {
        perm_cap.key[l] = permute_rows(perm_cap.key[l], perm);
        perm_cap.value[l] = permute_rows(perm_cap.value[l], perm);
        std::vector<double> pa(tokens);
        for (uint32_t i = 0; i < tokens; ++i) pa[i] = perm_cap.attention[l][perm[i]];
        perm_cap.attention[l] = pa;
    }
    KvFeatResult rperm;
    CHECK(kv_feat_extract_capture(perm_cap, cfg, rperm, &why) == KvFeatStatus::Ok);
    CHECK(max_vec_diff(ra, rperm) < 1e-8);
}

// -----------------------------------------------------------------------------
// 8. Head sharing overlap
// -----------------------------------------------------------------------------

void test_head_sharing() {
    KvFeatConfig cfg;
    std::string why;
    const uint32_t rows = 48, heads = 2, head_dim = 16;
    const uint32_t cols = heads * head_dim;

    // Head 1 duplicates scaled head 0 -> sharing ~1.
    KvFeatMatrix dup = make_random_matrix(rows, cols, 1818, 1.0, heads);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < head_dim; ++j) {
            dup.data[static_cast<size_t>(i) * cols + head_dim + j] =
                    1.7 * dup.data[static_cast<size_t>(i) * cols + j];
        }
    }
    KvFeatResult rd;
    CHECK(kv_feat_extract_matrix(dup, cfg, rd, &why) == KvFeatStatus::Ok);
    CHECK(rd.head_sharing_available);
    CHECK(rd.blocks[0].head_sharing_available);
    CHECK(vec_at(rd, KvFeatDim::HeadSharing) > 0.999);
    CHECK(std::fabs(vec_at(rd, KvFeatDim::HeadSharing) - rd.blocks[0].head_sharing) < 1e-12);

    // INDEPENDENT heads -> lower overlap.
    KvFeatMatrix indep = make_random_matrix(rows, cols, 1919, 1.0, heads);
    KvFeatResult ri;
    CHECK(kv_feat_extract_matrix(indep, cfg, ri, &why) == KvFeatStatus::Ok);
    CHECK(ri.head_sharing_available);
    CHECK(vec_at(ri, KvFeatDim::HeadSharing) < 0.85);
    CHECK(vec_at(rd, KvFeatDim::HeadSharing) >
          vec_at(ri, KvFeatDim::HeadSharing) + 0.15);

    // Single head -> typed absence flag, vector entry zero.
    KvFeatMatrix single = make_random_matrix(rows, head_dim, 2020, 1.0, 1);
    KvFeatResult rs;
    CHECK(kv_feat_extract_matrix(single, cfg, rs, &why) == KvFeatStatus::Ok);
    CHECK(!rs.head_sharing_available);
    CHECK(vec_at(rs, KvFeatDim::HeadSharing) == 0.0);

    // Within-head rotation leaves covariance cosine sharing invariant.
    std::vector<double> q = make_orthogonal(head_dim, 2121);
    KvFeatMatrix rot = indep;
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t j = 0; j < head_dim; ++j) {
                long double acc = 0.0L;
                for (uint32_t k = 0; k < head_dim; ++k) {
                    acc += static_cast<long double>(
                                   indep.data[static_cast<size_t>(i) * cols + h * head_dim + k]) *
                           static_cast<long double>(q[static_cast<size_t>(k) * head_dim + j]);
                }
                rot.data[static_cast<size_t>(i) * cols + h * head_dim + j] =
                        static_cast<double>(acc);
            }
        }
    }
    KvFeatResult rr;
    CHECK(kv_feat_extract_matrix(rot, cfg, rr, &why) == KvFeatStatus::Ok);
    CHECK(std::fabs(vec_at(ri, KvFeatDim::HeadSharing) -
                    vec_at(rr, KvFeatDim::HeadSharing)) < 1e-8);
}

// -----------------------------------------------------------------------------
// 9. Raw/f32/flat builders and callback source
// -----------------------------------------------------------------------------

void test_input_builders_and_callback() {
    KvFeatConfig cfg;
    std::string why;
    const uint32_t rows = 12, heads = 2, head_dim = 4, cols = heads * head_dim;
    KvFeatMatrix dm = make_random_matrix(rows, cols, 2222, 1.0, heads);
    // Round to float-exact values so comparisons are exact.
    std::vector<float> fdata(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < fdata.size(); ++i) {
        fdata[i] = static_cast<float>(std::round(dm.data[i] * 64.0) / 64.0);
        dm.data[i] = static_cast<double>(fdata[i]);
    }
    KvFeatResult rref;
    CHECK(kv_feat_extract_matrix(dm, cfg, rref, &why) == KvFeatStatus::Ok);

    KvFeatMatrix mf;
    CHECK(kv_feat_matrix_from_f32(fdata.data(), fdata.size(), rows, cols, heads, head_dim,
                                  mf, &why) == KvFeatStatus::Ok);
    CHECK(mf.rows == rows && mf.cols == cols && mf.heads == heads && mf.head_dim == head_dim);
    CHECK(mf.data == dm.data);
    KvFeatResult rf;
    CHECK(kv_feat_extract_matrix(mf, cfg, rf, &why) == KvFeatStatus::Ok);
    CHECK(rf.canonical_json == rref.canonical_json);
    CHECK(rf.sha256 == rref.sha256);

    // Raw little-endian float32 bytes.
    std::vector<uint8_t> raw(fdata.size() * 4);
    for (size_t i = 0; i < fdata.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &fdata[i], sizeof(bits));
        raw[i * 4 + 0] = static_cast<uint8_t>(bits & 0xffu);
        raw[i * 4 + 1] = static_cast<uint8_t>((bits >> 8) & 0xffu);
        raw[i * 4 + 2] = static_cast<uint8_t>((bits >> 16) & 0xffu);
        raw[i * 4 + 3] = static_cast<uint8_t>((bits >> 24) & 0xffu);
    }
    KvFeatMatrix mr;
    CHECK(kv_feat_matrix_from_raw_f32(raw.data(), raw.size(), rows, cols, heads, head_dim,
                                      mr, &why) == KvFeatStatus::Ok);
    CHECK(mr.data == dm.data);
    CHECK(kv_feat_matrix_from_raw_f32(raw.data(), raw.size() - 4, rows, cols, heads, head_dim,
                                      mr, &why) == KvFeatStatus::NoDataShape);
    CHECK(kv_feat_matrix_from_raw_f32(nullptr, raw.size(), rows, cols, heads, head_dim,
                                      mr, &why) == KvFeatStatus::NoDataMissing);
    KvFeatMatrix empty;
    CHECK(kv_feat_matrix_from_f32(nullptr, 0, 0, 0, 1, 1, empty, &why) ==
          KvFeatStatus::NoDataEmpty);
    std::vector<float> badf(fdata);
    badf[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_feat_matrix_from_f32(badf.data(), badf.size(), rows, cols, heads, head_dim,
                                  mf, &why) == KvFeatStatus::NoDataNonFinite);

    // Callback source reproduces capture extraction exactly.
    KvFeatCapture cap = make_capture(2, rows, heads, head_dim, 2323);
    struct Ctx {
        const KvFeatCapture * cap;
        int calls;
    };
    Ctx ctx{&cap, 0};
    struct Helper {
        static KvFeatStatus fill(uint32_t layer, KvFeatStream stream, KvFeatMatrix & out, void * user) {
            Ctx * c = static_cast<Ctx *>(user);
            ++c->calls;
            if (layer >= c->cap->layers) return KvFeatStatus::NoDataMissing;
            out = (stream == KvFeatStream::Key) ? c->cap->key[layer] : c->cap->value[layer];
            return KvFeatStatus::Ok;
        }
    };
    KvFeatCallbackSource src;
    src.layers = 2;
    src.tokens = rows;
    src.heads = heads;
    src.head_dim = head_dim;
    src.fill = &Helper::fill;
    src.user = &ctx;
    src.source_label = "SYNTHETIC";
    KvFeatResult rc, rcap;
    CHECK(kv_feat_extract_capture(cap, cfg, rcap, &why) == KvFeatStatus::Ok);
    CHECK(kv_feat_extract_callback(src, cfg, rc, &why) == KvFeatStatus::Ok);
    CHECK(ctx.calls == 4);
    CHECK(rc.canonical_json == rcap.canonical_json);
    CHECK(rc.sha256 == rcap.sha256);

    // Callback failure propagates typed status.
    struct FailHelper {
        static KvFeatStatus fill(uint32_t, KvFeatStream, KvFeatMatrix &, void *) {
            return KvFeatStatus::NoDataMissing;
        }
    };
    src.fill = &FailHelper::fill;
    CHECK(kv_feat_extract_callback(src, cfg, rc, &why) == KvFeatStatus::NoDataMissing);
    CHECK(why == "NODATA:missing-input");
    src.fill = nullptr;
    CHECK(kv_feat_extract_callback(src, cfg, rc, &why) == KvFeatStatus::NoDataMissing);
}

// -----------------------------------------------------------------------------
// 10. Canonical JSON / SHA / envelope tamper detection
// -----------------------------------------------------------------------------

void test_receipt_and_tamper() {
    KvFeatConfig cfg;
    std::string why;
    KvFeatCapture cap = make_capture(2, 16, 2, 8, 2424);
    cap.attention.resize(2);
    for (uint32_t l = 0; l < 2; ++l) cap.attention[l].assign(16, 1.0);
    KvFeatResult r;
    CHECK(kv_feat_extract_capture(cap, cfg, r, &why) == KvFeatStatus::Ok);
    CHECK(!r.canonical_json.empty());
    CHECK(r.sha256.size() == 64);
    CHECK(r.canonical_json.find("\"schema\":\"kvfeat.v1\"") != std::string::npos);
    CHECK(r.canonical_json.find("\"source_label\":\"SYNTHETIC\"") != std::string::npos);
    CHECK(r.canonical_json.find("\"classical_cpu\":true") != std::string::npos);
    CHECK(r.canonical_json.find("\"quantum_claim\":false") != std::string::npos);
    CHECK(r.canonical_json.find("\"feature_count\":28") != std::string::npos);
    CHECK(r.sha256 == kv_feat_sha256_hex(r.canonical_json));
    CHECK(kv_feat_canonical_json(r) == r.canonical_json);
    CHECK(kv_feat_result_sha256(r) == r.sha256);
    CHECK(kv_feat_verify_result_receipt(r, &why) == KvFeatStatus::Ok);

    std::string env;
    CHECK(kv_feat_serialize_receipt(r, env, &why) == KvFeatStatus::Ok);
    CHECK(env.rfind("KVFEAT1\nversion 1\nbody_len ", 0) == 0);
    CHECK(env.find("checksum ") != std::string::npos);
    CHECK(env.find("sha256 ") != std::string::npos);
    std::string body, sha;
    CHECK(kv_feat_verify_receipt_envelope(env, &body, &sha, &why) == KvFeatStatus::Ok);
    CHECK(body == r.canonical_json);
    CHECK(sha == r.sha256);

    // Tamper body byte -> checksum mismatch (checksum is checked first).
    std::string t = env;
    const size_t body_pos = env.find(r.canonical_json);
    CHECK(body_pos != std::string::npos);
    t[body_pos + 5] = (t[body_pos + 5] == 'a') ? 'b' : 'a';
    CHECK(kv_feat_verify_receipt_envelope(t, nullptr, nullptr, &why) ==
          KvFeatStatus::RedChecksumMismatch);
    CHECK(why == "RED:checksum-mismatch");

    // Tamper SHA line only -> SHA mismatch.
    t = env;
    const size_t sha_pos = t.find("sha256 ");
    CHECK(sha_pos != std::string::npos);
    const size_t hex_pos = t.find('\n', sha_pos) - 64;
    t[hex_pos] = (t[hex_pos] == '0') ? '1' : '0';
    CHECK(kv_feat_verify_receipt_envelope(t, nullptr, nullptr, &why) ==
          KvFeatStatus::RedShaMismatch);

    // Tamper checksum line only -> checksum mismatch.
    t = env;
    const size_t chk_pos = t.find("checksum ");
    const size_t chk_hex = t.find('\n', chk_pos) - 16;
    t[chk_hex] = (t[chk_hex] == '0') ? '1' : '0';
    CHECK(kv_feat_verify_receipt_envelope(t, nullptr, nullptr, &why) ==
          KvFeatStatus::RedChecksumMismatch);

    // Magic, version, truncation, trailing bytes, malformed header.
    t = env;
    t[0] = 'X';
    CHECK(kv_feat_verify_receipt_envelope(t, nullptr, nullptr, &why) ==
          KvFeatStatus::RedBadMagic);
    t = env;
    const size_t ver_pos = t.find("version 1");
    t[ver_pos + 8] = '2';
    CHECK(kv_feat_verify_receipt_envelope(t, nullptr, nullptr, &why) ==
          KvFeatStatus::RedUnsupportedVersion);
    t = env;
    t.resize(t.size() - 10);
    CHECK(kv_feat_verify_receipt_envelope(t, nullptr, nullptr, &why) ==
          KvFeatStatus::RedTruncatedCapture);
    t = env + "x";
    CHECK(kv_feat_verify_receipt_envelope(t, nullptr, nullptr, &why) ==
          KvFeatStatus::RedTrailingBytes);
    t = env;
    const size_t body_len_pos = t.find("body_len ");
    t[body_len_pos + 9] = 'x';
    CHECK(kv_feat_verify_receipt_envelope(t, nullptr, nullptr, &why) ==
          KvFeatStatus::RedMalformedEnvelope);
    CHECK(kv_feat_verify_receipt_envelope("", nullptr, nullptr, &why) ==
          KvFeatStatus::NoDataEmpty);

    // Tamper result struct -> verification detects mismatch.
    KvFeatResult tampered = r;
    tampered.feature_vector[0] = std::fmod(tampered.feature_vector[0] + 0.1, 1.0);
    CHECK(kv_feat_verify_result_receipt(tampered, &why) ==
          KvFeatStatus::RedTamperedFeature);
    CHECK(kv_feat_serialize_receipt(tampered, env, &why) ==
          KvFeatStatus::RedTamperedFeature);
    tampered = r;
    tampered.canonical_json[10] = (tampered.canonical_json[10] == 'a') ? 'b' : 'a';
    CHECK(kv_feat_verify_result_receipt(tampered, &why) ==
          KvFeatStatus::RedTamperedFeature);
    tampered = r;
    tampered.sha256[0] = (tampered.sha256[0] == '0') ? '1' : '0';
    CHECK(kv_feat_verify_result_receipt(tampered, &why) ==
          KvFeatStatus::RedShaMismatch);
}

// -----------------------------------------------------------------------------
// 11. Capture file serializer/parser and file IO
// -----------------------------------------------------------------------------

void test_capture_file() {
    KvFeatConfig cfg;
    std::string why;
    KvFeatCapture cap = make_capture(2, 16, 2, 4, 2525);
    cap.attention.resize(2);
    for (uint32_t l = 0; l < 2; ++l) {
        cap.attention[l].resize(16);
        for (uint32_t i = 0; i < 16; ++i) {
            cap.attention[l][i] = 1.0 + static_cast<double>((i + l) % 5);
        }
    }
    // Use float32-exact values for byte-stable round-trip.
    for (uint32_t l = 0; l < cap.layers; ++l) {
        for (double & v : cap.key[l].data) v = static_cast<double>(static_cast<float>(v));
        for (double & v : cap.value[l].data) v = static_cast<double>(static_cast<float>(v));
        for (double & v : cap.attention[l]) v = static_cast<double>(static_cast<float>(v));
    }
    KvFeatResult direct;
    CHECK(kv_feat_extract_capture(cap, cfg, direct, &why) == KvFeatStatus::Ok);

    std::vector<uint8_t> bytes;
    CHECK(kv_feat_capture_serialize(cap, cfg, bytes, &why) == KvFeatStatus::Ok);
    CHECK(bytes.size() > kKvFeatCaptureHeaderBytes);
    CHECK(std::memcmp(bytes.data(), "KVFCAP1", 7) == 0);
    CHECK(bytes[0 + 7] == 0);
    CHECK(bytes[28] == 2 && bytes[29] == 0 && bytes[30] == 0 && bytes[31] == 0); // attention flag
    CHECK(bytes[28] == 2);

    KvFeatCapture parsed;
    CHECK(kv_feat_capture_parse(bytes.data(), bytes.size(), cfg, parsed, &why) ==
          KvFeatStatus::Ok);
    CHECK(parsed.layers == cap.layers && parsed.tokens == cap.tokens &&
          parsed.heads == cap.heads && parsed.head_dim == cap.head_dim);
    CHECK(parsed.source_label == "SYNTHETIC");
    CHECK(parsed.attention.size() == cap.attention.size());
    for (uint32_t l = 0; l < cap.layers; ++l) {
        CHECK(parsed.key[l].data == cap.key[l].data);
        CHECK(parsed.value[l].data == cap.value[l].data);
        CHECK(parsed.attention[l] == cap.attention[l]);
    }
    KvFeatResult roundtrip;
    CHECK(kv_feat_extract_capture(parsed, cfg, roundtrip, &why) == KvFeatStatus::Ok);
    CHECK(roundtrip.canonical_json == direct.canonical_json);
    CHECK(roundtrip.sha256 == direct.sha256);

    // Tamper / parse guards.
    std::vector<uint8_t> t = bytes;
    t[0] = 'X';
    CHECK(kv_feat_capture_parse(t.data(), t.size(), cfg, parsed, &why) ==
          KvFeatStatus::RedBadMagic);
    t = bytes;
    t[8] = 2;
    CHECK(kv_feat_capture_parse(t.data(), t.size(), cfg, parsed, &why) ==
          KvFeatStatus::RedUnsupportedVersion);
    t = bytes;
    t.resize(t.size() - 1);
    CHECK(kv_feat_capture_parse(t.data(), t.size(), cfg, parsed, &why) ==
          KvFeatStatus::RedTruncatedCapture);
    t = bytes;
    t.push_back(0);
    CHECK(kv_feat_capture_parse(t.data(), t.size(), cfg, parsed, &why) ==
          KvFeatStatus::RedTrailingBytes);
    t = bytes;
    t[kKvFeatCaptureHeaderBytes + 3] ^= 0x01u;
    CHECK(kv_feat_capture_parse(t.data(), t.size(), cfg, parsed, &why) ==
          KvFeatStatus::RedShaMismatch);
    t = bytes;
    t[28] = 0x80; // unknown flag bit
    CHECK(kv_feat_capture_parse(t.data(), t.size(), cfg, parsed, &why) ==
          KvFeatStatus::RedMalformedCapture);
    t = bytes;
    t.resize(20);
    CHECK(kv_feat_capture_parse(t.data(), t.size(), cfg, parsed, &why) ==
          KvFeatStatus::RedTruncatedCapture);
    CHECK(kv_feat_capture_parse(nullptr, 0, cfg, parsed, &why) ==
          KvFeatStatus::NoDataEmpty);

    // Provenance label flag round-trip without claiming real captured data.
    // This is a synthetic test fixture explicitly marked CAPTURED only to
    // exercise the metadata flag; no real capture is involved.
    KvFeatCapture meta_cap = cap;
    meta_cap.source_label = "CAPTURED";
    std::vector<uint8_t> meta_bytes;
    CHECK(kv_feat_capture_serialize(meta_cap, cfg, meta_bytes, &why) == KvFeatStatus::Ok);
    CHECK((meta_bytes[28] & 1u) == 1u);
    KvFeatCapture meta_parsed;
    CHECK(kv_feat_capture_parse(meta_bytes.data(), meta_bytes.size(), cfg, meta_parsed, &why) ==
          KvFeatStatus::Ok);
    CHECK(meta_parsed.source_label == "CAPTURED");
    KvFeatResult meta_res;
    CHECK(kv_feat_extract_capture(meta_parsed, cfg, meta_res, &why) == KvFeatStatus::Ok);
    CHECK(meta_res.source_label == "CAPTURED");
    CHECK(meta_res.canonical_json.find("\"source_label\":\"CAPTURED\"") != std::string::npos);

    // File write/read in private scratch.
    const std::string path = "/tmp/opencode/r275/test_capture.bin";
    CHECK(kv_feat_capture_write_file(path, cap, cfg, &why) == KvFeatStatus::Ok);
    KvFeatCapture file_cap;
    CHECK(kv_feat_capture_read_file(path, cfg, file_cap, &why) == KvFeatStatus::Ok);
    KvFeatResult file_res;
    CHECK(kv_feat_extract_capture_file(path, cfg, file_res, &why) == KvFeatStatus::Ok);
    CHECK(file_res.canonical_json == direct.canonical_json);
    CHECK(kv_feat_capture_read_file("/tmp/opencode/r275/no_such_capture.bin",
                                    cfg, file_cap, &why) == KvFeatStatus::NoDataIo);
    std::remove(path.c_str());

    // Capture validation guards.
    KvFeatCapture inv = cap;
    inv.value.pop_back();
    CHECK(kv_feat_extract_capture(inv, cfg, roundtrip, &why) ==
          KvFeatStatus::NoDataShape);
    inv = cap;
    inv.attention[0][0] = -1.0;
    CHECK(kv_feat_extract_capture(inv, cfg, roundtrip, &why) ==
          KvFeatStatus::NoDataInvalidAttention);
    inv = cap;
    inv.source_label = "ALIEN";
    CHECK(kv_feat_extract_capture(inv, cfg, roundtrip, &why) ==
          KvFeatStatus::NoDataInvalidInput);
}

// -----------------------------------------------------------------------------
// 12. Degenerate / overflow-style guards
// -----------------------------------------------------------------------------

void test_overflow_and_degenerate() {
    KvFeatConfig cfg;
    std::string why;
    KvFeatResult r;

    // Huge finite magnitude data (long double accumulation avoids early loss).
    KvFeatMatrix big = make_random_matrix(8, 4, 2626, 1.0);
    for (double & v : big.data) v *= 1e100;
    CHECK(kv_feat_extract_matrix(big, cfg, r, &why) == KvFeatStatus::Ok);
    CHECK(vec_finite_bounded(r));
    CHECK(std::isfinite(r.rms));
    CHECK(r.rms > 1e90);

    // Over-range finite input that overflows a raw diagnostic fails closed RED.
    KvFeatMatrix huge = make_matrix(8, 4, 1, 4, std::vector<double>(32, 0.0));
    for (uint32_t i = 0; i < huge.rows; ++i) {
        for (uint32_t j = 0; j < huge.cols; ++j) {
            huge.data[static_cast<size_t>(i) * huge.cols + j] =
                    (0.2 + 0.1 * static_cast<double>((i + j) % 5)) *
                    std::numeric_limits<double>::max();
        }
    }
    KvFeatStatus st = kv_feat_extract_matrix(huge, cfg, r, &why);
    CHECK(st == KvFeatStatus::RedOverflow);
    CHECK(why == "RED:overflow-guard");

    // Shape overflow in raw bytes helper.
    KvFeatMatrix mf;
    std::vector<uint8_t> dummy(8, 0);
    CHECK(kv_feat_matrix_from_raw_f32(dummy.data(), dummy.size(),
                                      std::numeric_limits<uint32_t>::max(),
                                      std::numeric_limits<uint32_t>::max(),
                                      1, 1, mf, &why) == KvFeatStatus::NoDataBounds);

    // Config with tiny spectral Jacobi bound still yields finite deterministic
    // results for blocks larger than the bound (subspace iteration fallback).
    KvFeatConfig tiny = cfg;
    tiny.max_jacobi_dim = 8;
    KvFeatMatrix small_short = make_random_matrix(10, 10, 2828);
    CHECK(kv_feat_extract_matrix(small_short, tiny, r, &why) == KvFeatStatus::Ok);
    CHECK(vec_finite_bounded(r));
    CHECK(r.blocks[0].spectral_method == "subspace-iteration");
    double s = 0.0;
    for (double v : r.blocks[0].normalized_eigenvalues) s += v;
    CHECK(std::fabs(s - 1.0) < 1e-9);

    // Capture with too many layers fails closed.
    KvFeatCapture cap;
    cap.layers = kKvFeatMaxLayers + 1;
    cap.tokens = 4;
    cap.heads = 1;
    cap.head_dim = 2;
    cap.key.resize(cap.layers);
    cap.value.resize(cap.layers);
    CHECK(kv_feat_extract_capture(cap, cfg, r, &why) == KvFeatStatus::NoDataBounds);
}

} // namespace

int main() {
    test_hashes_status_config();
    test_validation_guards();
    test_spectral_features_and_naive_baseline();
    test_statistical_features();
    test_attention_features();
    test_invariance();
    test_capture_features_and_rotation();
    test_head_sharing();
    test_input_builders_and_callback();
    test_receipt_and_tamper();
    test_capture_file();
    test_overflow_and_degenerate();

    std::printf("kv_feature_extractor tests: passed=%d failed=%d\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
