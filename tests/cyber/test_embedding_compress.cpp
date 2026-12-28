// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module embedding_compress; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Synthetic unit test for deterministic embedding compression (clean-room R180).
// All fixtures are generated synthetic clustered embeddings. Classical CPU only;
// no quantum claim.

#include "cyber_llama/embedding_compress.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace ec = cyber_llama::embedding_compress;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool condition, const char * expression, int line) {
    ++g_checks;
    if (!condition) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
        ++g_failures;
    }
}

#define CHECK(condition) check((condition), #condition, __LINE__)

#define CHECK_NODATA(expression)                                               \
    do {                                                                       \
        const ec::Status sc_status = (expression);                             \
        CHECK(ec::status_is_nodata(sc_status));                                \
        CHECK(std::string(ec::status_token(sc_status)).rfind("NODATA:", 0u) == \
              0u);                                                             \
    } while (0)

#define CHECK_RED(expression)                                                  \
    do {                                                                       \
        const ec::Status sc_status = (expression);                             \
        CHECK(ec::status_is_red(sc_status));                                   \
        CHECK(std::string(ec::status_token(sc_status)).rfind("RED:", 0u) ==    \
              0u);                                                             \
    } while (0)

bool near(double a, double b, double tolerance) {
    return std::fabs(a - b) <= tolerance;
}

struct Rng {
    uint64_t state = 0;
    explicit Rng(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    double uniform() noexcept {
        return static_cast<double>(next() >> 11u) *
               (1.0 / 9007199254740992.0);
    }
    double normal_approx() noexcept {
        double sum = 0.0;
        for (int i = 0; i < 12; ++i) sum += uniform();
        return sum - 6.0;
    }
};

struct Synthetic {
    size_t dim = 0;
    size_t clusters = 0;
    size_t train_count = 0;
    size_t db_count = 0;
    size_t query_count = 0;
    std::vector<float> centers;
    std::vector<float> train;
    std::vector<float> db;
    std::vector<float> queries;
};

Synthetic make_clustered(size_t clusters, size_t dim, size_t train_per_cluster,
                         size_t db_per_cluster, size_t query_per_cluster,
                         size_t signal_start, uint64_t seed) {
    Synthetic data;
    data.dim = dim;
    data.clusters = clusters;
    data.train_count = clusters * train_per_cluster;
    data.db_count = clusters * db_per_cluster;
    data.query_count = clusters * query_per_cluster;
    Rng rng(seed);
    constexpr size_t kSignalWidth = 12u;
    data.centers.assign(clusters * dim, 0.0f);
    for (size_t c = 0; c < clusters; ++c) {
        for (size_t j = signal_start;
             j < dim && j < signal_start + kSignalWidth; ++j) {
            data.centers[c * dim + j] =
                static_cast<float>(2.5 * rng.normal_approx());
        }
    }
    auto fill = [&](size_t count, std::vector<float> * out) {
        out->assign(count * dim, 0.0f);
        for (size_t i = 0; i < count; ++i) {
            const size_t c = i % clusters;
            for (size_t j = 0; j < dim; ++j) {
                double value = 0.01 * rng.normal_approx();
                if (j >= signal_start && j < signal_start + kSignalWidth) {
                    value += static_cast<double>(data.centers[c * dim + j]) +
                             0.8 * rng.normal_approx();
                }
                (*out)[i * dim + j] = static_cast<float>(value);
            }
        }
    };
    fill(data.train_count, &data.train);
    fill(data.db_count, &data.db);
    fill(data.query_count, &data.queries);
    return data;
}

ec::Config make_config(ec::Method method, uint32_t dim, uint32_t out_dim,
                       ec::QuantMode quant = ec::QuantMode::None) {
    ec::Config config;
    config.method = method;
    config.input_dim = dim;
    config.output_dim = out_dim;
    config.quant = quant;
    config.seed = 0x51A7C0DEu;
    return config;
}

bool same_floats(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

void test_tokens_and_scope() {
    CHECK(std::string(ec::execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(ec::scope_note()).find("no-quantum") != std::string::npos);
    CHECK(std::string(ec::status_token(ec::Status::Ok)) == "OK");
    CHECK(ec::status_is_ok(ec::Status::Ok));
    CHECK_RED(ec::Status::RedBoundMissed);
    CHECK_RED(ec::Status::RedRetrievalDegraded);
    CHECK_NODATA(ec::Status::NoDataEmpty);
    CHECK_NODATA(ec::Status::NoDataChecksumMismatch);
    CHECK(std::string(ec::method_name(ec::Method::PcaSvd)) == "pca-svd");
    CHECK(std::string(ec::quant_name(ec::QuantMode::Product)) == "product");
}

void test_validation_and_nodata(const Synthetic & data) {
    const uint32_t dim = static_cast<uint32_t>(data.dim);
    const uint32_t out = 12u;
    ec::Config config = make_config(ec::Method::PcaSvd, dim, out);
    ec::Compressor comp;
    std::string reason;

    CHECK_NODATA(ec::fit(nullptr, data.train_count, config, &comp, &reason));
    CHECK_NODATA(ec::fit(data.train.data(), 0u, config, &comp, &reason));
    CHECK_NODATA(ec::fit(data.train.data(), 1u, config, &comp, &reason));
    CHECK_NODATA(ec::fit(data.train.data(), data.train_count, config, nullptr,
                         &reason));

    std::vector<float> bad = data.train;
    bad[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK_NODATA(ec::fit(bad.data(), data.train_count, config, &comp, &reason));
    bad[3] = std::numeric_limits<float>::infinity();
    CHECK_NODATA(ec::fit(bad.data(), data.train_count, config, &comp, &reason));

    ec::Config bad_config = config;
    bad_config.input_dim = 0u;
    CHECK_NODATA(ec::fit(data.train.data(), data.train_count, bad_config, &comp,
                         &reason));
    bad_config = config;
    bad_config.output_dim = 0u;
    CHECK_NODATA(ec::fit(data.train.data(), data.train_count, bad_config, &comp,
                         &reason));
    bad_config = config;
    bad_config.output_dim = dim + 1u;
    CHECK_NODATA(ec::fit(data.train.data(), data.train_count, bad_config, &comp,
                         &reason));
    bad_config = config;
    bad_config.method = ec::Method::JensenLindenstraussSparse;
    bad_config.jl_density = 0u;
    CHECK_NODATA(ec::fit(data.train.data(), data.train_count, bad_config, &comp,
                         &reason));
    bad_config = config;
    bad_config.quant = ec::QuantMode::Product;
    bad_config.pq_sub_dim = 5u;
    CHECK_NODATA(ec::fit(data.train.data(), data.train_count, bad_config, &comp,
                         &reason));
    bad_config = config;
    bad_config.pq_bits = 4u;
    bad_config.pq_sub_dim = 4u;
    bad_config.quant = ec::QuantMode::Product;
    CHECK_NODATA(ec::fit(data.train.data(), 8u, bad_config, &comp, &reason));
    bad_config = config;
    bad_config.target_delta = 0.0;
    CHECK_NODATA(ec::fit(data.train.data(), data.train_count, bad_config, &comp,
                         &reason));
    bad_config = config;
    bad_config.method = ec::Method::PcaSvd;
    bad_config.input_dim = ec::kHardMaxPcaDim + 1u;
    bad_config.output_dim = 8u;
    CHECK_NODATA(ec::fit(data.train.data(), data.train_count, bad_config, &comp,
                         &reason));

    // Shape overflow guard: count * dim exceeds hard element cap.
    float dummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    ec::Config huge = make_config(ec::Method::JensenLindenstraussDense, 1024u, 8u);
    CHECK_NODATA(ec::fit(dummy, 1u << 20, huge, &comp, &reason));

    // Fitted model guard paths.
    CHECK_NODATA(ec::transform(comp, data.train.data(), nullptr, &reason));
    CHECK(ec::fit(data.train.data(), data.train_count, config, &comp, &reason) ==
          ec::Status::Ok);
    ec::Compressor unfitted;
    std::vector<float> reduced;
    CHECK_NODATA(ec::transform(unfitted, data.train.data(), &reduced, &reason));
    CHECK_NODATA(ec::compress(comp, nullptr, nullptr, &reason));
    bad = data.train;
    bad[1] = std::numeric_limits<float>::infinity();
    ec::CompressedVector cv;
    CHECK_NODATA(ec::compress(comp, bad.data(), &cv, &reason));

    ec::CompressedVector good_cv;
    CHECK(ec::compress(comp, data.train.data(), &good_cv, &reason) ==
          ec::Status::Ok);
    ec::CompressedVector wrong = good_cv;
    wrong.output_dim += 1u;
    CHECK_NODATA(ec::decompress(comp, wrong, &reduced, &reason));
    wrong = good_cv;
    wrong.values.pop_back();
    CHECK_NODATA(ec::decompress(comp, wrong, &reduced, &reason));
    wrong = good_cv;
    wrong.int8_codes.push_back(1);
    CHECK_NODATA(ec::decompress(comp, wrong, &reduced, &reason));

    // Metric guards.
    double metric = 0.0;
    CHECK_NODATA(ec::cosine_similarity(data.train.data(), data.train.data(), 0u,
                                       &metric, &reason));
    std::vector<float> zeros(dim, 0.0f);
    CHECK_NODATA(ec::cosine_similarity(zeros.data(), zeros.data(), dim, &metric,
                                       &reason));
    CHECK_NODATA(ec::l2_distance(data.train.data(), nullptr, dim, &metric,
                                 &reason));
    bad = data.train;
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK_NODATA(ec::l2_distance(bad.data(), data.train.data(), dim, &metric,
                                 &reason));

    // Calibration/bound/retrieval guards.
    ec::CalibrationReport cal;
    CHECK_NODATA(ec::calibrate(data.train.data(), 3u, config, &comp, &cal,
                               &reason));
    ec::EmpiricalBound bound;
    CHECK_NODATA(ec::empirical_epsilon_delta(comp, data.train.data(), 1u, 0.05,
                                             0.5, &bound, &reason));
    CHECK_NODATA(ec::empirical_epsilon_delta(comp, data.train.data(), 8u, 0.0,
                                             0.5, &bound, &reason));
    CHECK_NODATA(ec::jl_epsilon_bound(0u, 10u, 0.05, &metric, &reason));
    CHECK_NODATA(ec::jl_epsilon_bound(8u, 1u, 0.05, &metric, &reason));

    ec::RetrievalReport rr;
    CHECK_NODATA(ec::evaluate_retrieval(comp, data.db.data(), data.db_count,
                                        data.queries.data(), data.query_count,
                                        0u, &rr, &reason));
    CHECK_NODATA(ec::evaluate_retrieval(comp, data.db.data(), data.db_count,
                                        data.queries.data(), data.query_count,
                                        static_cast<uint32_t>(data.db_count + 1u),
                                        &rr, &reason));
    CHECK_NODATA(ec::evaluate_retrieval(comp, data.db.data(), 0u,
                                        data.queries.data(), data.query_count,
                                        2u, &rr, &reason));
}

void test_determinism_and_transform() {
    const Synthetic data =
        make_clustered(6, 48, 40, 20, 6, 12, 0xA11CE123ull);
    const uint32_t dim = static_cast<uint32_t>(data.dim);
    const uint32_t out = 12u;
    std::string reason;

    // PCA determinism (same seed, same data => identical params and output).
    ec::Config pca = make_config(ec::Method::PcaSvd, dim, out);
    ec::Compressor pca_a;
    ec::Compressor pca_b;
    CHECK(ec::fit(data.train.data(), data.train_count, pca, &pca_a, &reason) ==
          ec::Status::Ok);
    pca.seed += 17u; // PCA ignores seed for the basis; still deterministic.
    CHECK(ec::fit(data.train.data(), data.train_count, pca, &pca_b, &reason) ==
          ec::Status::Ok);
    CHECK(same_floats(pca_a.params.matrix, pca_b.params.matrix));
    CHECK(same_floats(pca_a.params.center, pca_b.params.center));
    pca.seed = pca_a.params.seed;
    std::vector<float> ta;
    std::vector<float> tb;
    CHECK(ec::transform(pca_a, data.train.data(), &ta, &reason) ==
          ec::Status::Ok);
    CHECK(ec::transform(pca_b, data.train.data(), &tb, &reason) ==
          ec::Status::Ok);
    CHECK(same_floats(ta, tb));
    CHECK(ta.size() == out);
    for (float v : ta) CHECK(std::isfinite(v));

    // Dense and sparse seeded projections are reproducible, seed-sensitive.
    for (ec::Method method :
         {ec::Method::JensenLindenstraussDense,
          ec::Method::JensenLindenstraussSparse}) {
        ec::Config cfg = make_config(method, dim, out);
        ec::Compressor c1;
        ec::Compressor c2;
        CHECK(ec::fit(data.train.data(), data.train_count, cfg, &c1, &reason) ==
              ec::Status::Ok);
        CHECK(ec::fit(data.train.data(), data.train_count, cfg, &c2, &reason) ==
              ec::Status::Ok);
        CHECK(same_floats(c1.params.matrix, c2.params.matrix));
        std::vector<float> y1;
        std::vector<float> y2;
        CHECK(ec::transform(c1, data.train.data(), &y1, &reason) ==
              ec::Status::Ok);
        CHECK(ec::transform(c2, data.train.data(), &y2, &reason) ==
              ec::Status::Ok);
        CHECK(same_floats(y1, y2));

        ec::Config other = cfg;
        other.seed ^= 0x1234567u;
        ec::Compressor c3;
        CHECK(ec::fit(data.train.data(), data.train_count, other, &c3,
                      &reason) == ec::Status::Ok);
        CHECK(!same_floats(c1.params.matrix, c3.params.matrix));

        const bool is_sparse = method == ec::Method::JensenLindenstraussSparse;
        size_t nonzeros = 0;
        for (float v : c1.params.matrix) {
            if (v != 0.0f) ++nonzeros;
        }
        if (is_sparse) {
            CHECK(nonzeros == static_cast<size_t>(dim) * cfg.jl_density);
        } else {
            CHECK(nonzeros == static_cast<size_t>(dim) * out);
        }
    }

    // PCA truncation energy is monotone in output_dim on centered synthetic data.
    ec::Config pca8 = make_config(ec::Method::PcaSvd, dim, 8u);
    ec::Config pca16 = make_config(ec::Method::PcaSvd, dim, 16u);
    ec::Compressor c8;
    ec::Compressor c16;
    CHECK(ec::fit(data.train.data(), data.train_count, pca8, &c8, &reason) ==
          ec::Status::Ok);
    CHECK(ec::fit(data.train.data(), data.train_count, pca16, &c16, &reason) ==
          ec::Status::Ok);
    ec::DistortionStats s8;
    ec::DistortionStats s16;
    CHECK(ec::measure_distortion(c8, data.train.data(), data.train_count, &s8,
                                 &reason) == ec::Status::Ok);
    CHECK(ec::measure_distortion(c16, data.train.data(), data.train_count, &s16,
                                 &reason) == ec::Status::Ok);
    CHECK(s16.mean_relative_l2 <= s8.mean_relative_l2 + 1e-6);
    CHECK(s16.mean_cosine >= s8.mean_cosine - 1e-6);
    CHECK(s8.mean_cosine > 0.9);
    CHECK(s16.mean_cosine > 0.9);
}

void test_quantization_and_reduction() {
    const Synthetic data =
        make_clustered(6, 48, 40, 20, 6, 12, 0xA11CE123ull);
    const uint32_t dim = static_cast<uint32_t>(data.dim);
    const uint32_t out = 12u;
    std::string reason;

    for (ec::QuantMode quant :
         {ec::QuantMode::None, ec::QuantMode::Int8PerDim, ec::QuantMode::Product}) {
        ec::Config cfg = make_config(ec::Method::PcaSvd, dim, out, quant);
        ec::Compressor comp;
        CHECK(ec::fit(data.train.data(), data.train_count, cfg, &comp, &reason) ==
              ec::Status::Ok);
        CHECK(comp.params.fitted);
        CHECK(comp.params.output_dim == out);
        CHECK(comp.params.matrix.size() == static_cast<size_t>(dim) * out);

        ec::CompressedVector cv;
        CHECK(ec::compress(comp, data.train.data(), &cv, &reason) ==
              ec::Status::Ok);
        CHECK(cv.output_dim == out);
        std::vector<float> reduced;
        CHECK(ec::decompress(comp, cv, &reduced, &reason) == ec::Status::Ok);
        CHECK(reduced.size() == out);
        std::vector<float> recon;
        CHECK(ec::reconstruct(comp, cv, &recon, &reason) == ec::Status::Ok);
        CHECK(recon.size() == dim);
        for (float v : recon) CHECK(std::isfinite(v));

        if (quant == ec::QuantMode::None) {
            CHECK(cv.values.size() == out);
            CHECK(cv.int8_codes.empty() && cv.pq_codes.empty());
        } else if (quant == ec::QuantMode::Int8PerDim) {
            CHECK(cv.int8_codes.size() == out);
            CHECK(cv.values.empty() && cv.pq_codes.empty());
            CHECK(comp.params.quant_scales.size() == out);
        } else {
            CHECK(cv.pq_codes.size() == 3u);
            CHECK(cv.values.empty() && cv.int8_codes.empty());
            CHECK(comp.params.pq_num_subspaces == 3u);
            CHECK(comp.params.pq_codebook_size == 16u);
            CHECK(comp.params.pq_codebooks.size() == 3u * 16u * 4u);
            for (uint8_t code : cv.pq_codes) CHECK(code < 16u);
        }

        // Quantization determinism (identical codes and params across fits).
        ec::Compressor comp2;
        CHECK(ec::fit(data.train.data(), data.train_count, cfg, &comp2,
                      &reason) == ec::Status::Ok);
        ec::CompressedVector cv2;
        CHECK(ec::compress(comp2, data.train.data(), &cv2, &reason) ==
              ec::Status::Ok);
        CHECK(cv.int8_codes == cv2.int8_codes);
        CHECK(cv.pq_codes == cv2.pq_codes);
        CHECK(same_floats(cv.values, cv2.values));

        // Distortion stays bounded for all modes on clustered synthetic data.
        ec::DistortionStats stats;
        CHECK(ec::measure_distortion(comp, data.train.data(), data.train_count,
                                     &stats, &reason) == ec::Status::Ok);
        CHECK(stats.count == data.train_count);
        CHECK(std::isfinite(stats.mean_cosine));
        CHECK(stats.mean_cosine > 0.75);
        CHECK(stats.mean_relative_l2 < 0.8);
        std::printf("synthetic quant=%s mean_cos=%.4f mean_rel_l2=%.4f\n",
                    ec::quant_name(quant), stats.mean_cosine,
                    stats.mean_relative_l2);

        ec::ReductionReport reduction;
        CHECK(ec::reduction_report(comp, &reduction, &reason) == ec::Status::Ok);
        CHECK(reduction.input_dim == dim);
        CHECK(reduction.output_dim == out);
        CHECK(near(reduction.dimension_ratio,
                   static_cast<double>(dim) / out, 1e-12));
        CHECK(reduction.raw_bytes == static_cast<uint64_t>(dim) * 4u);
        CHECK(reduction.reduced_float_bytes ==
              static_cast<uint64_t>(out) * 4u);
        const uint64_t expected_bytes =
            quant == ec::QuantMode::None
                ? static_cast<uint64_t>(out) * 4u
                : (quant == ec::QuantMode::Int8PerDim ? out : 3u);
        CHECK(reduction.compressed_bytes == expected_bytes);
        CHECK(reduction.compressed_byte_ratio > 1.0);
        CHECK(near(reduction.compressed_byte_ratio,
                   static_cast<double>(reduction.raw_bytes) /
                       static_cast<double>(expected_bytes),
                   1e-12));
    }
}

void test_retrieval_and_calibration() {
    const Synthetic data =
        make_clustered(6, 48, 40, 20, 6, 12, 0xA11CE123ull);
    const uint32_t dim = static_cast<uint32_t>(data.dim);
    const uint32_t out = 12u;
    const uint32_t k = 5u;
    std::string reason;

    ec::Config cfg = make_config(ec::Method::PcaSvd, dim, out);
    cfg.target_epsilon = 0.5;
    cfg.target_delta = 0.05;

    ec::RetrievalBenchmark bench;
    const ec::Status status = ec::retrieval_benchmark(
        data.train.data(), data.train_count, data.db.data(), data.db_count,
        data.queries.data(), data.query_count, k, cfg, &bench, &reason);
    CHECK(status == ec::Status::Ok);
    CHECK(bench.input_dim == dim);
    CHECK(bench.output_dim == out);
    CHECK(bench.train_count == data.train_count);
    CHECK(bench.database_count == data.db_count);
    CHECK(bench.query_count == data.query_count);
    CHECK(bench.compressed_recall_at_k > 0.75);
    CHECK(bench.compressed_recall_at_k >
          bench.naive_truncation_recall_at_k + 0.25);
    CHECK(bench.random_projection_recall_at_k >
          bench.naive_truncation_recall_at_k + 0.05);
    CHECK(bench.compressed_beats_or_matches_naive);
    CHECK(near(bench.dimension_ratio, 4.0, 1e-12));
    CHECK(bench.compressed_byte_ratio > 1.0);
    std::printf("synthetic retrieval pca=%.3f naive=%.3f random=%.3f "
                "(k=%u db=%zu q=%zu)\n",
                bench.compressed_recall_at_k,
                bench.naive_truncation_recall_at_k,
                bench.random_projection_recall_at_k, k, data.db_count,
                data.query_count);

    // Full query-to-truth top1 mean cosine is finite and in [-1, 1].
    ec::Compressor comp;
    CHECK(ec::fit(data.train.data(), data.train_count, cfg, &comp, &reason) ==
          ec::Status::Ok);
    ec::RetrievalReport report;
    CHECK(ec::evaluate_retrieval(comp, data.db.data(), data.db_count,
                                 data.queries.data(), data.query_count, k,
                                 &report, &reason) == ec::Status::Ok);
    CHECK(near(report.recall_at_k, bench.compressed_recall_at_k, 1e-12));
    CHECK(report.mean_query_cosine_to_true_top1 >= -1.0 - 1e-9);
    CHECK(report.mean_query_cosine_to_true_top1 <= 1.0 + 1e-9);
    CHECK(report.mean_query_cosine_to_true_top1 > 0.2);

    // Int8 and Product embeddings still preserve retrieval over naive control.
    for (ec::QuantMode quant :
         {ec::QuantMode::Int8PerDim, ec::QuantMode::Product}) {
        ec::Config qcfg = make_config(ec::Method::PcaSvd, dim, out, quant);
        if (quant == ec::QuantMode::Product) qcfg.pq_sub_dim = 2u;
        ec::Compressor qcomp;
        CHECK(ec::fit(data.train.data(), data.train_count, qcfg, &qcomp,
                      &reason) == ec::Status::Ok);
        ec::RetrievalReport qreport;
        CHECK(ec::evaluate_retrieval(qcomp, data.db.data(), data.db_count,
                                     data.queries.data(), data.query_count, k,
                                     &qreport, &reason) == ec::Status::Ok);
        CHECK(qreport.recall_at_k > 0.5);
        CHECK(qreport.recall_at_k >
              bench.naive_truncation_recall_at_k + 0.15);
        std::printf("synthetic quant retrieval %s=%.3f\n",
                    ec::quant_name(quant), qreport.recall_at_k);
    }

    // Calibration split and empirical bound on holdout.
    ec::CalibrationReport cal;
    ec::Compressor cal_comp;
    const ec::Status cal_status =
        ec::calibrate(data.train.data(), data.train_count, cfg, &cal_comp,
                      &cal, &reason);
    CHECK(cal_status == ec::Status::Ok);
    CHECK(cal.train_count == (data.train_count * 7u) / 10u);
    CHECK(cal.holdout_count == data.train_count - cal.train_count);
    CHECK(cal.bound.pairs > 0u);
    CHECK(cal.bound.within_fraction > 0.9);
    CHECK(cal.bound.passed);
    CHECK(cal.holdout_distortion.mean_cosine > 0.9);
    CHECK(cal.bound.empirical_epsilon <= cfg.target_epsilon);
    std::printf("synthetic calibration epsilon=%.4f max=%.4f pairs=%llu "
                "cos=%.4f\n",
                cal.bound.empirical_epsilon, cal.bound.max_epsilon,
                static_cast<unsigned long long>(cal.bound.pairs),
                cal.holdout_distortion.mean_cosine);

    // Deterministic split/report across repeated calibrations.
    ec::CalibrationReport cal2;
    ec::Compressor cal_comp2;
    CHECK(ec::calibrate(data.train.data(), data.train_count, cfg, &cal_comp2,
                        &cal2, &reason) == ec::Status::Ok);
    CHECK(cal2.train_count == cal.train_count);
    CHECK(cal2.bound.pairs == cal.bound.pairs);
    CHECK(cal2.bound.empirical_epsilon == cal.bound.empirical_epsilon);
    CHECK(same_floats(cal_comp.params.matrix, cal_comp2.params.matrix));

    // Strict target forces an explicit RED while still returning a fitted model.
    ec::Config strict = cfg;
    strict.target_epsilon = 0.0;
    ec::CalibrationReport red_cal;
    ec::Compressor red_comp;
    CHECK_RED(ec::calibrate(data.train.data(), data.train_count, strict,
                            &red_comp, &red_cal, &reason));
    CHECK(!red_cal.passed);
    CHECK(red_comp.params.fitted);
    CHECK(red_cal.bound.empirical_epsilon > 0.0);

    // Empirical bounds and JL theoretical bound on JL projections.
    ec::Config dense = make_config(ec::Method::JensenLindenstraussDense, dim,
                                   out);
    ec::Compressor dense_comp;
    CHECK(ec::fit(data.train.data(), data.train_count, dense, &dense_comp,
                  &reason) == ec::Status::Ok);
    ec::EmpiricalBound jl_bound;
    CHECK(ec::empirical_epsilon_delta(dense_comp, data.train.data(),
                                      data.train_count, 0.05, 0.5, &jl_bound,
                                      &reason) == ec::Status::Ok);
    CHECK(jl_bound.pairs > 0u);
    CHECK(jl_bound.max_epsilon >= jl_bound.empirical_epsilon);
    CHECK(jl_bound.within_fraction >= 0.0 && jl_bound.within_fraction <= 1.0);
    double theoretical = 0.0;
    CHECK(ec::jl_epsilon_bound(out, data.train_count, 0.05, &theoretical,
                               &reason) == ec::Status::Ok);
    CHECK(theoretical > 0.0 && std::isfinite(theoretical));
    std::printf("synthetic jl empirical_eps=%.4f theoretical=%.4f\n",
                jl_bound.empirical_epsilon, theoretical);

    ec::Config sparse = make_config(ec::Method::JensenLindenstraussSparse, dim,
                                    24u);
    ec::Compressor sparse_comp;
    CHECK(ec::fit(data.train.data(), data.train_count, sparse, &sparse_comp,
                  &reason) == ec::Status::Ok);
    ec::DistortionStats sparse_stats;
    CHECK(ec::measure_distortion(sparse_comp, data.queries.data(),
                                 data.query_count, &sparse_stats, &reason) ==
          ec::Status::Ok);
    ec::EmpiricalBound sparse_bound;
    CHECK(ec::empirical_epsilon_delta(sparse_comp, data.train.data(),
                                      data.train_count, 0.05, 1.5,
                                      &sparse_bound, &reason) == ec::Status::Ok);
    CHECK(sparse_bound.pairs > 0u);
    CHECK(sparse_bound.max_epsilon >= sparse_bound.empirical_epsilon);
    CHECK(sparse_stats.mean_cosine > 0.5);
    std::printf("synthetic sparse jl recon cos=%.4f l2=%.4f\n",
                sparse_stats.mean_cosine, sparse_stats.mean_l2);
    CHECK(std::isfinite(sparse_stats.mean_l2));
}

void test_serialization_tamper() {
    const Synthetic data =
        make_clustered(6, 48, 40, 20, 6, 12, 0xA11CE123ull);
    const uint32_t dim = static_cast<uint32_t>(data.dim);
    const uint32_t out = 12u;
    std::string reason;

    struct Case {
        ec::Method method;
        ec::QuantMode quant;
    };
    const Case cases[] = {
        {ec::Method::PcaSvd, ec::QuantMode::None},
        {ec::Method::PcaSvd, ec::QuantMode::Int8PerDim},
        {ec::Method::PcaSvd, ec::QuantMode::Product},
        {ec::Method::JensenLindenstraussDense, ec::QuantMode::Int8PerDim},
        {ec::Method::JensenLindenstraussSparse, ec::QuantMode::None},
    };

    for (const Case & item : cases) {
        ec::Config cfg = make_config(item.method, dim, out, item.quant);
        ec::Compressor comp;
        CHECK(ec::fit(data.train.data(), data.train_count, cfg, &comp, &reason) ==
              ec::Status::Ok);
        std::vector<uint8_t> bytes;
        CHECK(ec::serialize_params(comp, &bytes, &reason) == ec::Status::Ok);
        CHECK(bytes.size() > ec::kHeaderBytes + 4u);
        const uint32_t checksum = ec::serialized_params_checksum(bytes);
        CHECK(checksum != 0u);

        ec::Compressor restored;
        CHECK(ec::deserialize_params(bytes.data(), bytes.size(), &restored,
                                     &reason) == ec::Status::Ok);
        CHECK(ec::validate_params(restored.params, &reason) == ec::Status::Ok);
        std::vector<uint8_t> bytes2;
        CHECK(ec::serialize_params(restored, &bytes2, &reason) == ec::Status::Ok);
        CHECK(bytes == bytes2);
        CHECK(ec::serialized_params_checksum(bytes2) == checksum);

        // Transform/compress results match after roundtrip.
        std::vector<float> t1;
        std::vector<float> t2;
        CHECK(ec::transform(comp, data.queries.data(), &t1, &reason) ==
              ec::Status::Ok);
        CHECK(ec::transform(restored, data.queries.data(), &t2, &reason) ==
              ec::Status::Ok);
        CHECK(same_floats(t1, t2));
        ec::CompressedVector cv1;
        ec::CompressedVector cv2;
        CHECK(ec::compress(comp, data.queries.data(), &cv1, &reason) ==
              ec::Status::Ok);
        CHECK(ec::compress(restored, data.queries.data(), &cv2, &reason) ==
              ec::Status::Ok);
        CHECK(cv1.int8_codes == cv2.int8_codes);
        CHECK(cv1.pq_codes == cv2.pq_codes);
        CHECK(same_floats(cv1.values, cv2.values));

        // Payload tamper -> checksum mismatch.
        std::vector<uint8_t> tampered = bytes;
        tampered[ec::kHeaderBytes + 4u] ^= 0x01u;
        CHECK_NODATA(ec::deserialize_params(tampered.data(), tampered.size(),
                                            &restored, &reason));
        CHECK(ec::deserialize_params(tampered.data(), tampered.size(),
                                     &restored, &reason) ==
              ec::Status::NoDataChecksumMismatch);
        // Checksum byte tamper.
        tampered = bytes;
        tampered.back() ^= 0x80u;
        CHECK(ec::deserialize_params(tampered.data(), tampered.size(),
                                     &restored, &reason) ==
              ec::Status::NoDataChecksumMismatch);
        // Magic tamper -> invalid header.
        tampered = bytes;
        tampered[0] = 'X';
        CHECK(ec::deserialize_params(tampered.data(), tampered.size(),
                                     &restored, &reason) ==
              ec::Status::NoDataInvalidHeader);
        // Version tamper -> invalid header.
        tampered = bytes;
        tampered[4] = static_cast<uint8_t>(tampered[4] ^ 0x01u);
        CHECK(ec::deserialize_params(tampered.data(), tampered.size(),
                                     &restored, &reason) ==
              ec::Status::NoDataInvalidHeader);
        // Truncation -> truncated (or checksum if in the CRC tail).
        tampered.assign(bytes.begin(), bytes.begin() + 20);
        CHECK(ec::deserialize_params(tampered.data(), tampered.size(),
                                     &restored, &reason) ==
              ec::Status::NoDataTruncated);
        tampered.assign(bytes.begin(), bytes.end() - 1u);
        CHECK(ec::deserialize_params(tampered.data(), tampered.size(),
                                     &restored, &reason) ==
              ec::Status::NoDataChecksumMismatch);
        // Trailing data -> trailing (CRC is over the declared size, but the
        // trailing-byte check runs after the checksum over the full buffer).
        tampered = bytes;
        tampered.push_back(0u);
        CHECK_NODATA(ec::deserialize_params(tampered.data(), tampered.size(),
                                            &restored, &reason));
        // Null / short input guards.
        CHECK_NODATA(ec::deserialize_params(nullptr, bytes.size(), &restored,
                                            &reason));
        CHECK_NODATA(ec::deserialize_params(bytes.data(), 3u, &restored,
                                            &reason));
        CHECK_NODATA(ec::deserialize_params(bytes.data(), bytes.size(), nullptr,
                                            &reason));
    }
}

void test_small_performance() {
    const Synthetic data =
        make_clustered(6, 48, 40, 20, 6, 12, 0xA11CE123ull);
    const uint32_t dim = static_cast<uint32_t>(data.dim);
    const uint32_t out = 12u;
    ec::Config cfg = make_config(ec::Method::PcaSvd, dim, out,
                                 ec::QuantMode::Int8PerDim);
    std::string reason;
    const auto start = std::chrono::steady_clock::now();
    ec::Compressor comp;
    CHECK(ec::fit(data.train.data(), data.train_count, cfg, &comp, &reason) ==
          ec::Status::Ok);
    ec::CompressedVector cv;
    std::vector<float> out_vec;
    constexpr int kIterations = 500;
    for (int i = 0; i < kIterations; ++i) {
        const size_t idx = static_cast<size_t>(i) % data.db_count;
        CHECK(ec::compress(comp, data.db.data() + idx * dim, &cv, &reason) ==
              ec::Status::Ok);
        CHECK(ec::decompress(comp, cv, &out_vec, &reason) == ec::Status::Ok);
    }
    CHECK(out_vec.size() == out);
    const auto end = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(end - start).count();
    std::printf("synthetic perf: fit(240x48 pca12) + %d compress/decompress "
                "= %.2f ms\n",
                kIterations, ms);
    CHECK(ms < 5000.0);
}

} // namespace

int main() {
    test_tokens_and_scope();
    const Synthetic data =
        make_clustered(6, 48, 40, 20, 6, 12, 0xA11CE123ull);
    test_validation_and_nodata(data);
    test_determinism_and_transform();
    test_quantization_and_reduction();
    test_retrieval_and_calibration();
    test_serialization_tamper();
    test_small_performance();

    std::printf("synthetic embedding_compress test: %d checks, %d failures\n",
                g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
