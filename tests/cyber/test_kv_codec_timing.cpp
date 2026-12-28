// Standalone C++17 unit test for cyber_llama::kvtiming (R258).
// Zero external test framework dependencies.
//
// ALL FIXTURES AND CALLBACKS BELOW ARE SYNTHETIC. Work is deterministic busy
// loops, not real KV codecs; this test verifies instrumentation, statistics,
// typed fail-closed guards and receipt sealing, not performance claims.

#include "cyber_llama/kv_codec_timing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace kt = cyber_llama::kvtiming;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

bool near(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool hex64(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

volatile uint64_t g_sink = 0u;

uint64_t busy_work(uint32_t iterations, const uint8_t * in, size_t n) {
    uint64_t acc = 0x9e3779b97f4a7c15ULL;
    for (uint32_t i = 0; i < iterations; ++i) {
        const uint8_t b = (n > 0u) ? in[i % n] : static_cast<uint8_t>(i);
        acc = (acc * 1315423911ULL) ^ (acc >> 7) ^
              (static_cast<uint64_t>(b) + i);
    }
    g_sink = acc;
    return acc;
}

struct WorkSpec {
    std::string id;
    uint32_t encode_iters = 100u;
    uint32_t decode_iters = 100u;
    uint64_t memory_bytes = 0u;
    bool shrink_half = false;
    bool fail_encode = false;
    bool fail_decode = false;
    std::string error = "boom";
};

kt::CodecSpec make_work_codec(const WorkSpec & ws) {
    kt::CodecSpec spec;
    spec.id = ws.id;
    spec.declared_memory_bytes = 0u;
    spec.encode = [ws](const uint8_t * in, size_t n,
                       std::vector<uint8_t> & out) -> kt::OpResult {
        if (ws.fail_encode) {
            return kt::OpResult{false, ws.error, 0u};
        }
        busy_work(ws.encode_iters, in, n);
        if (ws.shrink_half) {
            const size_t m = n > 1u ? n / 2u : (n > 0u ? 1u : 0u);
            out.resize(m);
            for (size_t i = 0; i < m; ++i) {
                const uint8_t b = (n > 0u) ? in[i] : 0u;
                out[i] = static_cast<uint8_t>(b ^ 0x5au);
            }
        } else {
            out.assign(in, in + n);
        }
        return kt::OpResult{true, "", ws.memory_bytes};
    };
    spec.decode = [ws](const uint8_t * in, size_t n,
                       std::vector<uint8_t> & out) -> kt::OpResult {
        if (ws.fail_decode) {
            return kt::OpResult{false, ws.error, 0u};
        }
        busy_work(ws.decode_iters, in, n);
        if (ws.shrink_half) {
            // Synthetic "decode" copies the encoded byte stream; deliberately
            // lossy, so the harness must report roundtrip_exact == false.
            out.assign(in, in + n);
        } else {
            out.assign(in, in + n);
        }
        return kt::OpResult{true, "", ws.memory_bytes};
    };
    return spec;
}

const kt::CodecResult * find_codec(const kt::RunReceipt & r,
                                   const std::string & id) {
    for (const kt::CodecResult & c : r.codecs) {
        if (c.id == id) {
            return &c;
        }
    }
    return nullptr;
}

const kt::CodecComparison * find_comparison(const kt::RunReceipt & r,
                                            const std::string & id) {
    for (const kt::CodecComparison & c : r.comparisons) {
        if (c.candidate_id == id) {
            return &c;
        }
    }
    return nullptr;
}

void test_sha_and_rng() {
    CHECK(kt::sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(kt::sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(hex64(kt::sha256_hex("hello")));
    CHECK(kt::is_sha256_hex(kt::sha256_hex("x")));
    CHECK(!kt::is_sha256_hex("ABC"));
    CHECK(!kt::is_sha256_hex("xyz"));

    kt::Rng a(42u), b(42u), c(43u);
    CHECK(a.next() == b.next());
    CHECK(a.next() == b.next());
    CHECK(kt::Rng(42u).next() != c.next());
    kt::Rng u(7u);
    for (int i = 0; i < 32; ++i) {
        const double x = u.unit();
        CHECK(x >= 0.0 && x < 1.0);
        const uint64_t v = u.bounded(5u);
        CHECK(v < 5u);
    }
    CHECK(kt::Rng(0u).bounded(0u) == 0u);
}

void test_fixtures() {
    kt::FixtureSpec spec;
    spec.seed = 1234u;
    spec.size = 257u;
    spec.pattern = 0u;
    const kt::Fixture f1 = kt::make_fixture(spec);
    const kt::Fixture f2 = kt::make_fixture(spec);
    CHECK(f1.bytes.size() == 257u);
    CHECK(f1.bytes == f2.bytes);
    CHECK(f1.sha256 == f2.sha256);
    CHECK(hex64(f1.sha256));
    CHECK(f1.sha256 == kt::sha256_hex(
                            reinterpret_cast<const char *>(f1.bytes.data()),
                            f1.bytes.size()));
    spec.seed = 1235u;
    const kt::Fixture f3 = kt::make_fixture(spec);
    CHECK(f3.sha256 != f1.sha256);

    for (uint8_t pattern = 1u; pattern <= 3u; ++pattern) {
        spec.seed = 9u;
        spec.size = 64u;
        spec.pattern = pattern;
        const kt::Fixture fp = kt::make_fixture(spec);
        CHECK(fp.bytes.size() == 64u);
        CHECK(hex64(fp.sha256));
        CHECK(fp.sha256 == kt::sha256_hex(
                               reinterpret_cast<const char *>(fp.bytes.data()),
                               fp.bytes.size()));
    }
    spec.pattern = 0u;
    spec.size = 0u;
    const kt::Fixture bad = kt::make_fixture(spec);
    CHECK(bad.bytes.empty());
    CHECK(bad.sha256 == "NODATA:invalid-fixture-spec");
    spec.size = 10u;
    spec.pattern = 9u;
    CHECK(kt::make_fixture(spec).sha256 == "NODATA:invalid-fixture-spec");
}

void test_stats() {
    kt::StatsConfig cfg;
    cfg.min_samples = 3u;
    cfg.bootstrap_resamples = 200u;
    cfg.bootstrap_seed = 77u;

    const std::vector<double> five = {1.0, 2.0, 3.0, 4.0, 5.0};
    const kt::RobustStats st = kt::analyze_samples(five, cfg);
    CHECK(st.defined());
    CHECK(st.status_token == "OBSERVED");
    CHECK(st.count == 5u);
    CHECK(near(st.min_ns, 1.0));
    CHECK(near(st.max_ns, 5.0));
    CHECK(near(st.mean_ns, 3.0));
    CHECK(near(st.median_ns, 3.0));
    CHECK(near(st.p90_ns, 4.6));
    CHECK(near(st.p95_ns, 4.8));
    CHECK(near(st.mad_ns, 1.0));
    CHECK(near(st.scaled_mad_ns, 1.4826));
    CHECK(st.bootstrap_defined);
    CHECK(st.bootstrap_lower_ns <= st.median_ns + 1e-12);
    CHECK(st.bootstrap_upper_ns >= st.median_ns - 1e-12);
    CHECK(st.bootstrap_lower_ns <= st.bootstrap_upper_ns);
    CHECK(st.bootstrap_lower_ns > 0.0);

    // Deterministic bootstrap: same seed => identical CI.
    const kt::RobustStats st2 = kt::analyze_samples(five, cfg);
    CHECK(st.bootstrap_lower_ns == st2.bootstrap_lower_ns);
    CHECK(st.bootstrap_upper_ns == st2.bootstrap_upper_ns);

    const std::vector<double> equal = {7.0, 7.0, 7.0, 7.0};
    const kt::RobustStats eq = kt::analyze_samples(equal, cfg);
    CHECK(eq.defined());
    CHECK(near(eq.median_ns, 7.0));
    CHECK(near(eq.mad_ns, 0.0));
    CHECK(eq.bootstrap_defined);
    CHECK(near(eq.bootstrap_lower_ns, 7.0));
    CHECK(near(eq.bootstrap_upper_ns, 7.0));

    const std::vector<double> zeros = {0.0, 0.0, 0.0};
    const kt::RobustStats z = kt::analyze_samples(zeros, cfg);
    CHECK(z.status == kt::Status::NoData);
    CHECK(z.status_token == "NODATA:zero-time");
    CHECK(!z.defined());

    const std::vector<double> two = {1.0, 2.0};
    const kt::RobustStats ins = kt::analyze_samples(two, cfg);
    CHECK(ins.status == kt::Status::NoData);
    CHECK(ins.status_token == "NODATA:insufficient-samples");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    CHECK(kt::analyze_samples({1.0, nan, 3.0}, cfg).status_token ==
          "RED:nonfinite-sample");
    CHECK(kt::analyze_samples({1.0, inf, 3.0}, cfg).status_token ==
          "RED:nonfinite-sample");
    CHECK(kt::analyze_samples({-1.0, 2.0, 3.0}, cfg).status_token ==
          "RED:negative-sample");

    kt::StatsConfig bad = cfg;
    bad.min_samples = 0u;
    CHECK(kt::analyze_samples(five, bad).status_token ==
          "RED:invalid-config");
    bad = cfg;
    bad.outlier_mad_k = nan;
    CHECK(kt::analyze_samples(five, bad).status_token ==
          "RED:invalid-config");
    bad = cfg;
    bad.bootstrap_confidence = 1.5;
    CHECK(kt::analyze_samples(five, bad).status_token ==
          "RED:invalid-config");

    // Outliers.
    const std::vector<double> with_outlier = {10.0, 10.0, 10.0, 10.0, 10.0,
                                              1000.0};
    const kt::OutlierReport rep = kt::detect_outliers(with_outlier, cfg);
    CHECK(rep.defined);
    CHECK(rep.count == 1u);
    CHECK(rep.indices.size() == 1u && rep.indices[0] == 5u);
    CHECK(rep.mask.size() == with_outlier.size() && !rep.mask[0] &&
          rep.mask[5]);
    const kt::OutlierReport none =
        kt::detect_outliers({5.0, 5.0, 5.0, 5.0}, cfg);
    CHECK(none.defined);
    CHECK(none.count == 0u);
    CHECK(kt::detect_outliers({1.0}, cfg).status_token ==
          "NODATA:insufficient-samples");
}

void test_wilcoxon_and_comparison() {
    std::vector<double> base;
    std::vector<double> slower;
    std::vector<double> faster;
    std::vector<double> same;
    for (int i = 0; i < 12; ++i) {
        const double v = 100.0 + static_cast<double>((i * 7) % 5);
        base.push_back(v);
        slower.push_back(v * 1.5 + 0.5);
        faster.push_back(v * 0.5 - 0.5);
        same.push_back(v);
    }
    const kt::WilcoxonResult w_slow =
        kt::wilcoxon_signed_rank(base, slower, 0.05);
    CHECK(w_slow.defined);
    CHECK(w_slow.exact);
    CHECK(w_slow.n_pairs == 12u);
    CHECK(w_slow.n_nonzero == 12u);
    CHECK(near(w_slow.w_plus, 78.0));
    CHECK(near(w_slow.w_minus, 0.0));
    CHECK(w_slow.p_value < 0.05);
    CHECK(w_slow.significant);

    const kt::WilcoxonResult w_fast =
        kt::wilcoxon_signed_rank(base, faster, 0.05);
    CHECK(w_fast.defined);
    CHECK(w_fast.w_plus == 0.0);
    CHECK(w_fast.w_minus > 0.0);
    CHECK(w_fast.significant);

    const kt::WilcoxonResult w_same =
        kt::wilcoxon_signed_rank(base, same, 0.05);
    CHECK(!w_same.defined);
    CHECK(w_same.status_token == "NODATA:zero-differences");

    CHECK(kt::wilcoxon_signed_rank({1.0}, {1.0, 2.0}, 0.05).status_token ==
          "RED:unpaired-size-mismatch");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(kt::wilcoxon_signed_rank({1.0, nan, 2.0}, {2.0, 3.0, 4.0}, 0.05)
              .status_token == "RED:nonfinite-sample");
    CHECK(kt::wilcoxon_signed_rank({1.0, 2.0}, {2.0, 3.0}, 0.0)
              .status_token == "RED:invalid-config");
    CHECK(kt::wilcoxon_signed_rank({}, {}, 0.05).status_token ==
          "NODATA:insufficient-samples");

    // Large-n normal approximation path (n > 16).
    std::vector<double> big_base;
    std::vector<double> big_slow;
    for (int i = 0; i < 20; ++i) {
        const double v = 100.0 + static_cast<double>(i);
        big_base.push_back(v);
        big_slow.push_back(v * 2.0 + 3.0);
    }
    const kt::WilcoxonResult w_big =
        kt::wilcoxon_signed_rank(big_base, big_slow, 0.05);
    CHECK(w_big.defined);
    CHECK(!w_big.exact);
    CHECK(w_big.significant);
    CHECK(w_big.p_value < 0.05);

    kt::ComparisonConfig ccfg;
    ccfg.stats.min_samples = 3u;
    ccfg.stats.bootstrap_resamples = 200u;
    ccfg.stats.bootstrap_seed = 123u;
    ccfg.bootstrap_seed = 456u;
    ccfg.bootstrap_resamples = 200u;
    ccfg.alpha = 0.05;
    ccfg.regression_ratio_threshold = 1.15;
    ccfg.improvement_ratio_threshold = 0.87;

    const kt::RatioComparison cmp_slow =
        kt::compare_paired(base, slower, ccfg);
    CHECK(cmp_slow.defined);
    CHECK(cmp_slow.status_token == "OBSERVED");
    CHECK(cmp_slow.ratio > 1.4);
    CHECK(cmp_slow.speedup < 0.8);
    CHECK(near(cmp_slow.ratio * cmp_slow.speedup, 1.0, 1e-9));
    CHECK(cmp_slow.ratio_ci_defined);
    CHECK(cmp_slow.ratio_ci_lower <= cmp_slow.ratio_ci_upper);
    CHECK(cmp_slow.ratio_ci_lower > 1.2);
    CHECK(cmp_slow.wilcoxon.significant);
    CHECK(cmp_slow.regression);
    CHECK(!cmp_slow.improvement);
    CHECK(cmp_slow.verdict == "REGRESSION");

    const kt::RatioComparison cmp_slow2 =
        kt::compare_paired(base, slower, ccfg);
    CHECK(cmp_slow2.ratio_ci_lower == cmp_slow.ratio_ci_lower);
    CHECK(cmp_slow2.ratio_ci_upper == cmp_slow.ratio_ci_upper);
    CHECK(cmp_slow2.wilcoxon.p_value == cmp_slow.wilcoxon.p_value);

    const kt::RatioComparison cmp_fast =
        kt::compare_paired(base, faster, ccfg);
    CHECK(cmp_fast.defined);
    CHECK(cmp_fast.ratio < 0.7);
    CHECK(cmp_fast.improvement);
    CHECK(!cmp_fast.regression);
    CHECK(cmp_fast.verdict == "IMPROVEMENT");

    const kt::RatioComparison cmp_same =
        kt::compare_paired(base, same, ccfg);
    CHECK(cmp_same.defined);
    CHECK(near(cmp_same.ratio, 1.0));
    CHECK(!cmp_same.regression && !cmp_same.improvement);
    CHECK(cmp_same.verdict == "SIMILAR");
    CHECK(cmp_same.wilcoxon.status_token == "NODATA:zero-differences");

    CHECK(kt::compare_paired({1.0, 2.0, 3.0}, {1.0, 2.0}, ccfg)
              .status_token == "RED:unpaired-size-mismatch");
    CHECK(kt::compare_paired({0.0, 0.0, 0.0}, {1.0, 2.0, 3.0}, ccfg)
              .status_token == "NODATA:zero-time");
    CHECK(kt::compare_paired({1.0, nan, 3.0}, {1.0, 2.0, 3.0}, ccfg)
              .status_token == "RED:nonfinite-sample");
    kt::ComparisonConfig bad = ccfg;
    bad.alpha = 1.0;
    CHECK(kt::compare_paired(base, slower, bad).status_token ==
          "RED:invalid-config");
    bad = ccfg;
    bad.regression_ratio_threshold = nan;
    CHECK(kt::compare_paired(base, slower, bad).status_token ==
          "RED:invalid-config");
    CHECK(!kt::valid_comparison_config(bad));
}

void test_schedule() {
    const auto s1 = kt::build_schedule(5u, 4u, 11u, 999u);
    const auto s2 = kt::build_schedule(5u, 4u, 11u, 999u);
    const auto s3 = kt::build_schedule(5u, 4u, 11u, 1000u);
    CHECK(!s1.empty());
    CHECK(s1.size() == 5u * 4u);
    CHECK(kt::schedule_sha256(s1) == kt::schedule_sha256(s2));
    CHECK(hex64(kt::schedule_sha256(s1)));
    CHECK(kt::schedule_sha256(s1) != kt::schedule_sha256(s3));

    std::vector<uint32_t> per_codec(5u, 0u);
    for (uint32_t r = 0; r < 4u; ++r) {
        std::vector<uint32_t> seen(5u, 0u);
        for (const auto & e : s1) {
            if (e.round != r) {
                continue;
            }
            CHECK(e.codec_index < 5u);
            CHECK(e.iterations > 0u);
            if (e.codec_index < 5u) {
                seen[e.codec_index]++;
                per_codec[e.codec_index] += e.iterations;
            }
        }
        for (uint32_t c = 0; c < 5u; ++c) {
            CHECK(seen[c] == 1u);
        }
    }
    for (uint32_t c = 0; c < 5u; ++c) {
        CHECK(per_codec[c] == 11u);
    }
    CHECK(kt::build_schedule(0u, 2u, 5u, 1u).empty());
    CHECK(kt::build_schedule(2u, 0u, 5u, 1u).empty());
    CHECK(kt::build_schedule(2u, 2u, 0u, 1u).empty());
}

void test_benchmark_harness() {
    kt::TimingConfig cfg;
    cfg.warmup_iterations = 2u;
    cfg.measured_iterations = 9u;
    cfg.rounds = 3u;
    cfg.fixture_seed = 4321u;
    cfg.fixture_bytes = 256u;
    cfg.fixture_pattern = 0u;
    cfg.order_seed = 555u;
    cfg.baseline_id = "fast";
    cfg.stats.min_samples = 3u;
    cfg.stats.bootstrap_resamples = 100u;
    cfg.stats.bootstrap_seed = 888u;
    cfg.compare.stats = cfg.stats;
    cfg.compare.bootstrap_resamples = 100u;
    cfg.compare.bootstrap_seed = 999u;
    cfg.compare.alpha = 0.05;
    cfg.compare.regression_ratio_threshold = 1.15;
    cfg.compare.improvement_ratio_threshold = 0.87;

    WorkSpec fast_spec;
    fast_spec.id = "fast";
    fast_spec.encode_iters = 120u;
    fast_spec.decode_iters = 120u;
    fast_spec.memory_bytes = 512u;
    WorkSpec slow_spec;
    slow_spec.id = "slow";
    slow_spec.encode_iters = 12000u;
    slow_spec.decode_iters = 12000u;
    slow_spec.memory_bytes = 768u;
    WorkSpec compact_spec;
    compact_spec.id = "compact";
    compact_spec.encode_iters = 150u;
    compact_spec.decode_iters = 150u;
    compact_spec.memory_bytes = 0u;
    compact_spec.shrink_half = true;

    const std::vector<kt::CodecSpec> codecs = {
        make_work_codec(fast_spec), make_work_codec(slow_spec),
        make_work_codec(compact_spec)};

    const kt::RunReceipt r = kt::run_benchmark(codecs, cfg);
    CHECK(r.status == kt::Status::Ok);
    CHECK(r.status_token == "OBSERVED");
    CHECK(r.fixture_label == "SYNTHETIC");
    CHECK(starts_with(r.execution_class, "classical-cpu"));
    CHECK(hex64(r.fixture_sha256));
    CHECK(hex64(r.schedule_sha256));
    CHECK(hex64(r.receipt_sha256));
    CHECK(!r.canonical_json.empty());
    CHECK(r.canonical_json == kt::canonical_json(r));
    CHECK(r.receipt_sha256 == kt::sha256_hex(r.canonical_json));
    CHECK(r.fixture_bytes == 256u);
    CHECK(r.warmup_iterations == 2u);
    CHECK(r.measured_iterations == 9u);
    CHECK(r.rounds == 3u);
    CHECK(r.baseline_id == "fast");
    CHECK(!r.cpu_affinity.empty());
    CHECK(!r.environment_note.empty());
    CHECK(!r.noise_note.empty());
    CHECK(r.notes.size() >= 3u);
    CHECK(!r.notes.empty() && starts_with(r.notes[0], "SYNTHETIC"));
    CHECK(r.codecs.size() == 3u);
    // Deterministic sorted id order.
    CHECK(r.codecs[0].id == "compact");
    CHECK(r.codecs[1].id == "fast");
    CHECK(r.codecs[2].id == "slow");

    const kt::CodecResult * fast = find_codec(r, "fast");
    const kt::CodecResult * slow = find_codec(r, "slow");
    const kt::CodecResult * compact = find_codec(r, "compact");
    CHECK(fast != nullptr && slow != nullptr && compact != nullptr);
    if (fast && slow && compact) {
        CHECK(fast->status == kt::Status::Ok);
        CHECK(slow->status == kt::Status::Ok);
        CHECK(compact->status == kt::Status::Ok);
        CHECK(fast->encode.measured_samples_ns.size() == 9u);
        CHECK(fast->decode.measured_samples_ns.size() == 9u);
        CHECK(fast->encode.warmup_samples_ns.size() == 2u);
        CHECK(fast->decode.warmup_samples_ns.size() == 2u);
        CHECK(fast->encode.warmup_count == 2u);
        CHECK(fast->encode.measured_count == 9u);
        CHECK(fast->encode.failed_calls == 0u);
        CHECK(fast->encode.timed_out_calls == 0u);
        CHECK(fast->encode.stats.defined());
        CHECK(fast->encode.stats.count == 9u);
        CHECK(fast->encode.stats.median_ns > 0.0);
        CHECK(fast->encode.stats.p90_ns >= fast->encode.stats.median_ns);
        CHECK(fast->encode.stats.p95_ns >= fast->encode.stats.p90_ns);
        CHECK(fast->encode.stats.bootstrap_defined);
        CHECK(fast->encode.outliers.defined);
        CHECK(fast->encode.outliers.mask.size() == 9u);
        CHECK(fast->encode.throughput_defined);
        CHECK(fast->encode.ops_per_sec > 0.0);
        CHECK(fast->encode.bytes_per_sec > 0.0);
        CHECK(fast->encode.memory_defined);
        CHECK(fast->encode.memory_bytes_touched == 512u);
        CHECK(near(fast->encode.memory_ratio, 2.0));
        CHECK(fast->decode.memory_bytes_touched == 512u);
        CHECK(fast->encode.warmup_defined);
        CHECK(fast->encode.warmup_count == 2u);
        CHECK(std::isfinite(fast->encode.cold_warm_ratio));
        CHECK(fast->encode.cold_warm_ratio > 0.0);
        CHECK(std::isfinite(fast->encode.cache_effect_ns));
        CHECK(fast->roundtrip_checked);
        CHECK(fast->roundtrip_exact);
        CHECK(fast->compression_defined);
        CHECK(near(fast->compression_ratio, 1.0));
        CHECK(fast->total_median_ns > 0.0);
        CHECK(near(fast->total_median_ns,
                   fast->encode.stats.median_ns +
                       fast->decode.stats.median_ns,
                   1e-6));
        CHECK(slow->encode.memory_bytes_touched == 768u);
        CHECK(near(slow->encode.memory_ratio, 3.0));
        CHECK(!compact->encode.memory_defined);
        CHECK(!compact->decode.memory_defined);
        CHECK(compact->compression_defined);
        CHECK(near(compact->compression_ratio, 2.0));
        CHECK(compact->roundtrip_checked);
        CHECK(!compact->roundtrip_exact);

        // Generous margins: slow does 100x the deterministic busy work.
        CHECK(fast->encode.stats.median_ns < slow->encode.stats.median_ns);
        CHECK(fast->decode.stats.median_ns < slow->decode.stats.median_ns);
        CHECK(fast->total_median_ns < slow->total_median_ns);
        CHECK(slow->rank == 3u);
        CHECK(fast->rank >= 1u && fast->rank <= 2u);
        CHECK(compact->rank >= 1u && compact->rank <= 2u);
    }

    CHECK(r.comparisons.size() == 2u);
    const kt::CodecComparison * cmp_slow = find_comparison(r, "slow");
    const kt::CodecComparison * cmp_compact = find_comparison(r, "compact");
    CHECK(cmp_slow != nullptr && cmp_compact != nullptr);
    if (cmp_slow) {
        CHECK(cmp_slow->baseline_id == "fast");
        CHECK(cmp_slow->encode.defined);
        CHECK(cmp_slow->decode.defined);
        CHECK(cmp_slow->total.defined);
        CHECK(cmp_slow->total.ratio > 1.5);
        CHECK(cmp_slow->total.regression);
        CHECK(cmp_slow->regression);
        CHECK(cmp_slow->verdict == "REGRESSION");
        CHECK(cmp_slow->total.ratio_ci_defined);
        CHECK(cmp_slow->total.wilcoxon.defined);
    }
    if (cmp_compact) {
        CHECK(cmp_compact->baseline_id == "fast");
        CHECK(cmp_compact->encode.defined);
        CHECK(cmp_compact->verdict == "SIMILAR" ||
              cmp_compact->verdict == "IMPROVEMENT" ||
              cmp_compact->verdict == "REGRESSION");
    }

    // Verification and deterministic resealing.
    const kt::Verification v = kt::verify_receipt(r);
    CHECK(v.ok);
    CHECK(v.status_token == "OBSERVED");

    kt::RunReceipt resealed = r;
    resealed.canonical_json.clear();
    resealed.receipt_sha256.clear();
    kt::seal_receipt(resealed);
    CHECK(resealed.canonical_json == r.canonical_json);
    CHECK(resealed.receipt_sha256 == r.receipt_sha256);
    CHECK(kt::verify_receipt(resealed).ok);

    // Input order independence for sorted codecs and schedule.
    std::vector<kt::CodecSpec> reversed(codecs.rbegin(), codecs.rend());
    const kt::RunReceipt r_rev = kt::run_benchmark(reversed, cfg);
    CHECK(r_rev.schedule_sha256 == r.schedule_sha256);
    CHECK(r_rev.codecs.size() == r.codecs.size());
    for (size_t i = 0; i < r_rev.codecs.size() && i < r.codecs.size(); ++i) {
        CHECK(r_rev.codecs[i].id == r.codecs[i].id);
    }
    CHECK(kt::verify_receipt(r_rev).ok);

    // Tamper guards.
    kt::RunReceipt t1 = r;
    t1.codecs[1].encode.stats.median_ns *= 2.0;
    const kt::Verification v1 = kt::verify_receipt(t1);
    CHECK(!v1.ok);
    CHECK(v1.status_token == "RED:receipt-tamper");

    kt::RunReceipt t2 = r;
    t2.notes.push_back("tampered-note");
    const kt::Verification v2 = kt::verify_receipt(t2);
    CHECK(!v2.ok);
    CHECK(v2.status_token == "RED:receipt-tamper");

    kt::RunReceipt t3 = r;
    t3.canonical_json[3] = (t3.canonical_json[3] == 'a') ? 'b' : 'a';
    CHECK(kt::verify_receipt(t3).status_token == "RED:receipt-tamper");

    kt::RunReceipt t4 = r;
    t4.receipt_sha256[0] = (t4.receipt_sha256[0] == '0') ? '1' : '0';
    const kt::Verification v4 = kt::verify_receipt(t4);
    CHECK(!v4.ok);
    CHECK(v4.status_token == "RED:receipt-digest-mismatch");

    kt::RunReceipt t5 = r;
    t5.receipt_sha256 = "not-a-sha";
    CHECK(kt::verify_receipt(t5).status_token ==
          "RED:receipt-digest-invalid");

    kt::RunReceipt t6 = r;
    t6.canonical_json.clear();
    CHECK(kt::verify_receipt(t6).status_token == "RED:receipt-missing");
}

void test_failure_and_guard_modes() {
    kt::TimingConfig base_cfg;
    base_cfg.warmup_iterations = 1u;
    base_cfg.measured_iterations = 3u;
    base_cfg.rounds = 1u;
    base_cfg.fixture_bytes = 64u;
    base_cfg.fixture_seed = 11u;
    base_cfg.order_seed = 22u;
    base_cfg.stats.min_samples = 3u;
    base_cfg.stats.bootstrap_resamples = 20u;
    base_cfg.compare.stats = base_cfg.stats;
    base_cfg.compare.bootstrap_resamples = 20u;

    WorkSpec ok_spec;
    ok_spec.id = "synthetic_ok";
    ok_spec.encode_iters = 80u;
    ok_spec.decode_iters = 80u;
    const kt::CodecSpec ok_codec = make_work_codec(ok_spec);

    // Failing encode.
    WorkSpec fail_enc = ok_spec;
    fail_enc.id = "failing_encode";
    fail_enc.fail_encode = true;
    const kt::RunReceipt r_fe =
        kt::run_benchmark({make_work_codec(fail_enc)}, base_cfg);
    CHECK(r_fe.status == kt::Status::Rejected);
    CHECK(starts_with(r_fe.status_token, "RED:encode-failed"));
    CHECK(!r_fe.codecs.empty() &&
          r_fe.codecs[0].encode.failed_calls >= 1u);
    CHECK(kt::verify_receipt(r_fe).ok);

    // Failing decode (encode succeeds first).
    WorkSpec fail_dec = ok_spec;
    fail_dec.id = "failing_decode";
    fail_dec.fail_decode = true;
    const kt::RunReceipt r_fd =
        kt::run_benchmark({make_work_codec(fail_dec)}, base_cfg);
    CHECK(r_fd.status == kt::Status::Rejected);
    CHECK(starts_with(r_fd.status_token, "RED:decode-failed"));
    CHECK(!r_fd.codecs.empty() &&
          r_fd.codecs[0].decode.failed_calls >= 1u);
    CHECK(kt::verify_receipt(r_fd).ok);

    // Insufficient measured samples.
    kt::TimingConfig ins_cfg = base_cfg;
    ins_cfg.warmup_iterations = 0u;
    ins_cfg.measured_iterations = 2u;
    ins_cfg.stats.min_samples = 3u;
    const kt::RunReceipt r_ins = kt::run_benchmark({ok_codec}, ins_cfg);
    CHECK(r_ins.status == kt::Status::NoData);
    CHECK(r_ins.status_token == "NODATA:insufficient-samples");
    CHECK(kt::verify_receipt(r_ins).ok);

    // Budget exhaustion (1 ns total budget).
    kt::TimingConfig budget_cfg = base_cfg;
    budget_cfg.budget_ns = 1u;
    const kt::RunReceipt r_budget =
        kt::run_benchmark({ok_codec}, budget_cfg);
    CHECK(r_budget.status == kt::Status::NoData);
    CHECK(r_budget.status_token == "NODATA:budget-exceeded");
    CHECK(kt::verify_receipt(r_budget).ok);

    // Per-op timeout (1 ns timeout on a busy-loop callback).
    kt::TimingConfig timeout_cfg = base_cfg;
    timeout_cfg.per_op_timeout_ns = 1u;
    const kt::RunReceipt r_timeout =
        kt::run_benchmark({ok_codec}, timeout_cfg);
    CHECK(r_timeout.status == kt::Status::NoData);
    CHECK(r_timeout.status_token == "NODATA:op-timeout");
    CHECK(kt::verify_receipt(r_timeout).ok);

    // Invalid configs.
    kt::TimingConfig bad_cfg = base_cfg;
    bad_cfg.measured_iterations = 0u;
    const kt::RunReceipt r_bad1 = kt::run_benchmark({ok_codec}, bad_cfg);
    CHECK(r_bad1.status == kt::Status::Rejected);
    CHECK(r_bad1.status_token == "RED:invalid-config");
    CHECK(kt::verify_receipt(r_bad1).ok);

    bad_cfg = base_cfg;
    bad_cfg.fixture_bytes = 0u;
    CHECK(kt::run_benchmark({ok_codec}, bad_cfg).status_token ==
          "RED:invalid-config");

    bad_cfg = base_cfg;
    bad_cfg.compare.alpha = std::numeric_limits<double>::quiet_NaN();
    CHECK(kt::run_benchmark({ok_codec}, bad_cfg).status_token ==
          "RED:invalid-config");

    bad_cfg = base_cfg;
    bad_cfg.rounds = 0u;
    CHECK(kt::run_benchmark({ok_codec}, bad_cfg).status_token ==
          "RED:invalid-config");

    // Invalid codec sets.
    const kt::RunReceipt r_empty = kt::run_benchmark({}, base_cfg);
    CHECK(r_empty.status == kt::Status::NoData);
    CHECK(r_empty.status_token == "NODATA:no-codecs");
    CHECK(kt::verify_receipt(r_empty).ok);

    kt::CodecSpec dup = ok_codec;
    const kt::RunReceipt r_dup = kt::run_benchmark({ok_codec, dup}, base_cfg);
    CHECK(r_dup.status == kt::Status::Rejected);
    CHECK(r_dup.status_token == "RED:duplicate-codec-id");

    kt::CodecSpec empty_id = ok_codec;
    empty_id.id.clear();
    CHECK(kt::run_benchmark({empty_id}, base_cfg).status_token ==
          "RED:invalid-codec-id");

    kt::CodecSpec missing_cb;
    missing_cb.id = "missing";
    missing_cb.encode = ok_codec.encode;
    CHECK(kt::run_benchmark({missing_cb}, base_cfg).status_token ==
          "RED:invalid-codec-callback");

    kt::TimingConfig missing_base = base_cfg;
    missing_base.baseline_id = "does-not-exist";
    CHECK(kt::run_benchmark({ok_codec}, missing_base).status_token ==
          "RED:baseline-not-found");
}

} // namespace

int main() {
    test_sha_and_rng();
    test_fixtures();
    test_stats();
    test_wilcoxon_and_comparison();
    test_schedule();
    test_benchmark_harness();
    test_failure_and_guard_modes();

    std::printf("test_kv_codec_timing: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    if (g_tr.failed != 0) {
        return 1;
    }
    return 0;
}
