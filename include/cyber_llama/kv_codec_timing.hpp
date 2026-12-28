#pragma once

// -----------------------------------------------------------------------------
// R258 clean-room deterministic CPU timing/statistics harness for KV codecs.
//
// Honesty / scope statement:
//   - CLASSICAL CPU harness only. C++17 standard library only (plus an optional
//     best-effort POSIX affinity query on Linux). No GPU, network, wall-clock,
//     quantum-speedup or physical-spacetime claim is made.
//   - All input fixtures are deterministic bytes generated from a seed and are
//     labelled SYNTHETIC. Timing numbers produced here describe caller supplied
//     callbacks on this machine at this moment; they are NOT evidence of model
//     quality, production throughput or compression efficacy.
//   - Timing uses std::chrono::steady_clock (monotonic). CPU frequency scaling,
//     SMT, co-tenants and OS scheduling are uncontrolled noise sources; the
//     harness mitigates drift with seeded round-order randomization, warmup,
//     robust statistics (median/MAD/percentiles), paired bootstrap CIs and a
//     Wilcoxon signed-rank test. Affinity is observed and optionally pinned on a
//     best-effort basis; failure is reported, never hidden.
//   - Typed fail-closed status tokens:
//       Ok       -> "OBSERVED"
//       NoData   -> "NODATA:<reason>" (insufficient samples, zero time,
//                   budget/timeout exhaustion, no codecs)
//       Rejected -> "RED:<reason>" (invalid config/codec, duplicate id,
//                   callback failure, nonfinite/negative sample, tamper)
//   - The receipt is canonical JSON sealed with SHA-256 over the receipt body
//     (which excludes `canonical_json` and `receipt_sha256`). `verify_receipt`
//     recomputes both and rejects any tamper.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvtiming {

constexpr uint32_t kSchemaVersion = 1u;
constexpr size_t kMaxFixtureBytes = 16u * 1024u * 1024u;
constexpr uint32_t kMaxIterations = 100000u;
constexpr uint32_t kMaxRounds = 256u;
constexpr uint32_t kMaxBootstrapResamples = 100000u;
constexpr size_t kMaxCodecs = 64u;

const char * execution_class() noexcept;
const char * scope_note() noexcept;
const char * fixture_label() noexcept;
const char * classical_note() noexcept;

enum class Status : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(Status status) noexcept;

// -----------------------------------------------------------------------------
// Deterministic helpers: SHA-256, PRNG, synthetic fixture
// -----------------------------------------------------------------------------

std::string sha256_hex(const std::string & bytes);
std::string sha256_hex(const void * data, size_t len);
bool is_sha256_hex(const std::string & s) noexcept;

// SplitMix64 deterministic PRNG (not cryptographic).
struct Rng {
    explicit Rng(uint64_t seed) noexcept;
    uint64_t next() noexcept;
    double unit() noexcept;                // [0,1)
    uint64_t bounded(uint64_t bound) noexcept; // [0,bound), bound>0
    uint64_t state = 0;
};

// pattern: 0 = PRNG bytes, 1 = ramp, 2 = constant 0xA5, 3 = sparse spikes.
struct FixtureSpec {
    uint64_t seed = 0x5232353846495831ULL;
    size_t size = 4096u;
    uint8_t pattern = 0u;
};

struct Fixture {
    uint64_t seed = 0u;
    size_t size = 0u;
    uint8_t pattern = 0u;
    std::vector<uint8_t> bytes;
    std::string sha256;
};

// Deterministic fixture. Invalid spec (size 0 or > kMaxFixtureBytes, pattern>3)
// yields an empty fixture with sha256 "NODATA:invalid-fixture-spec".
Fixture make_fixture(const FixtureSpec & spec);

// -----------------------------------------------------------------------------
// Robust statistics
// -----------------------------------------------------------------------------

struct StatsConfig {
    uint32_t min_samples = 3u;
    uint32_t bootstrap_resamples = 1000u;
    uint64_t bootstrap_seed = 0x5232353832353832ULL;
    double bootstrap_confidence = 0.95;
    double outlier_mad_k = 3.5;
};

bool valid_stats_config(const StatsConfig & cfg) noexcept;

struct RobustStats {
    Status status = Status::NoData;
    std::string status_token = "NODATA:not-computed";
    uint64_t count = 0u;
    double min_ns = 0.0;
    double max_ns = 0.0;
    double mean_ns = 0.0;
    double median_ns = 0.0;
    double p90_ns = 0.0;
    double p95_ns = 0.0;
    double mad_ns = 0.0;
    double scaled_mad_ns = 0.0;
    double bootstrap_lower_ns = 0.0;
    double bootstrap_upper_ns = 0.0;
    bool bootstrap_defined = false;
    uint32_t bootstrap_resamples = 0u;
    uint64_t bootstrap_seed = 0u;
    bool defined() const noexcept { return status == Status::Ok; }
};

// Rejects nonfinite/negative samples, returns NoData for too few samples or
// zero median time, otherwise computes median/p90/p95/MAD/scaled-MAD and a
// deterministic percentile bootstrap CI of the median.
RobustStats analyze_samples(const std::vector<double> & samples_ns,
                            const StatsConfig & cfg = StatsConfig{});

struct OutlierReport {
    bool defined = false;
    std::string status_token = "NODATA:not-computed";
    uint64_t count = 0u;
    std::vector<uint64_t> indices;
    std::vector<bool> mask;
    double median_ns = 0.0;
    double scaled_mad_ns = 0.0;
    double threshold_ns = 0.0;
};

// Outlier if |x - median| > k * 1.4826 * MAD. If MAD == 0, any sample differing
// from the median is flagged. Undefined when samples cannot be analyzed.
OutlierReport detect_outliers(const std::vector<double> & samples_ns,
                              const StatsConfig & cfg = StatsConfig{});

struct WilcoxonResult {
    bool defined = false;
    std::string status_token = "NODATA:not-computed";
    uint64_t n_pairs = 0u;
    uint64_t n_nonzero = 0u;
    double w_plus = 0.0;
    double w_minus = 0.0;
    double z = 0.0;
    double p_value = 0.0;
    bool exact = false;
    bool significant = false;
};

// Paired two-sided Wilcoxon signed-rank test over (candidate - baseline).
// Exact DP enumeration for <=16 nonzero pairs (average ranks supported),
// normal approximation with continuity and tie correction above that.
WilcoxonResult wilcoxon_signed_rank(const std::vector<double> & baseline_ns,
                                    const std::vector<double> & candidate_ns,
                                    double alpha = 0.05);

struct ComparisonConfig {
    StatsConfig stats;
    uint64_t bootstrap_seed = 0x5232353832353833ULL;
    uint32_t bootstrap_resamples = 1000u;
    double alpha = 0.05;
    double regression_ratio_threshold = 1.15;   // candidate slower if ratio >
    double improvement_ratio_threshold = 0.87;  // candidate faster if ratio <
};

bool valid_comparison_config(const ComparisonConfig & cfg) noexcept;

struct RatioComparison {
    bool defined = false;
    std::string status_token = "NODATA:not-computed";
    double baseline_median_ns = 0.0;
    double candidate_median_ns = 0.0;
    double ratio = 0.0;       // candidate_median / baseline_median
    double speedup = 0.0;     // baseline_median / candidate_median
    double ratio_ci_lower = 0.0;
    double ratio_ci_upper = 0.0;
    bool ratio_ci_defined = false;
    double delta_median_ns = 0.0;
    WilcoxonResult wilcoxon;
    bool regression = false;
    bool improvement = false;
    std::string verdict = "NODATA:not-computed"; // REGRESSION|IMPROVEMENT|SIMILAR
};

// Paired comparison of candidate against baseline. Regression requires ratio
// above threshold and (when defined) Wilcoxon p < alpha; improvement is the
// symmetric faster-side check. Equal sizes required (RED:unpaired-size-mismatch).
RatioComparison compare_paired(const std::vector<double> & baseline_ns,
                               const std::vector<double> & candidate_ns,
                               const ComparisonConfig & cfg = ComparisonConfig{});

// -----------------------------------------------------------------------------
// Seeded round-order schedule
// -----------------------------------------------------------------------------

struct ScheduleEntry {
    uint32_t round = 0u;
    uint32_t codec_index = 0u;
    uint32_t iterations = 0u;
};

// Each round is an independent Fisher-Yates permutation of [0,codec_count),
// driven by SplitMix64 from order_seed mixed with the round index. Total
// iterations per codec equals measured_iterations (remainder to early rounds).
std::vector<ScheduleEntry> build_schedule(size_t codec_count,
                                          uint32_t rounds,
                                          uint32_t measured_iterations,
                                          uint64_t order_seed);

std::string schedule_sha256(const std::vector<ScheduleEntry> & schedule);

// -----------------------------------------------------------------------------
// Codec callbacks and measurement results
// -----------------------------------------------------------------------------

struct OpResult {
    bool ok = true;
    std::string error;         // optional diagnostic on failure
    uint64_t memory_bytes = 0u; // bytes touched by this call (0 = undeclared)
};

using CodecOp = std::function<OpResult(const uint8_t * in,
                                       size_t in_size,
                                       std::vector<uint8_t> & out)>;

struct CodecSpec {
    std::string id;
    CodecOp encode;
    CodecOp decode;
    uint64_t declared_memory_bytes = 0u; // fallback when OpResult reports 0
};

struct TimingConfig {
    std::string protocol_id = "r258-kv-codec-timing";
    uint32_t warmup_iterations = 2u;
    uint32_t measured_iterations = 9u;
    uint32_t rounds = 3u;
    uint64_t order_seed = 0x5232353832353832ULL;
    uint64_t fixture_seed = 0x5232353846495831ULL;
    size_t fixture_bytes = 4096u;
    uint8_t fixture_pattern = 0u;
    uint64_t budget_ns = 0u;          // 0 = unlimited total wall budget
    uint64_t per_op_timeout_ns = 0u;  // 0 = unlimited per call
    bool pin_cpu = false;
    int32_t cpu_index = -1;
    std::string baseline_id;          // empty = first codec id sorted
    StatsConfig stats;
    ComparisonConfig compare;
};

struct OpTiming {
    Status status = Status::NoData;
    std::string status_token = "NODATA:not-measured";
    RobustStats stats;
    OutlierReport outliers;
    std::vector<double> warmup_samples_ns;
    std::vector<double> measured_samples_ns;
    uint64_t warmup_count = 0u;
    uint64_t measured_count = 0u;
    uint64_t failed_calls = 0u;
    uint64_t timed_out_calls = 0u;
    double ops_per_sec = 0.0;
    double bytes_per_sec = 0.0;
    bool throughput_defined = false;
    uint64_t memory_bytes_touched = 0u;
    double memory_ratio = 0.0;
    bool memory_defined = false;
    double warmup_first_ns = 0.0;
    double warmup_median_ns = 0.0;
    bool warmup_defined = false;
    double first_measured_ns = 0.0;
    double cold_warm_ratio = 0.0;
    double cache_effect_ns = 0.0;
};

struct CodecResult {
    std::string id;
    Status status = Status::NoData;
    std::string status_token = "NODATA:not-run";
    uint32_t rank = 0u; // 1-based by total_median_ns ascending; 0 = unranked
    size_t input_bytes = 0u;
    size_t encoded_bytes = 0u;
    double compression_ratio = 0.0;
    bool compression_defined = false;
    bool roundtrip_checked = false;
    bool roundtrip_exact = false;
    double total_median_ns = 0.0;
    OpTiming encode;
    OpTiming decode;
};

struct CodecComparison {
    std::string baseline_id;
    std::string candidate_id;
    RatioComparison encode;
    RatioComparison decode;
    RatioComparison total;
    bool regression = false;
    std::string verdict = "NODATA:not-compared";
};

// -----------------------------------------------------------------------------
// Receipt and driver
// -----------------------------------------------------------------------------

struct RunReceipt {
    Status status = Status::NoData;
    std::string status_token = "NODATA:not-run";
    uint32_t schema_version = kSchemaVersion;
    std::string protocol_id;
    std::string execution_class;
    std::string scope_note;
    std::string fixture_label = "SYNTHETIC";
    std::string fixture_sha256;
    size_t fixture_bytes = 0u;
    uint64_t order_seed = 0u;
    uint64_t fixture_seed = 0u;
    uint64_t bootstrap_seed = 0u;
    uint32_t warmup_iterations = 0u;
    uint32_t measured_iterations = 0u;
    uint32_t rounds = 0u;
    uint32_t bootstrap_resamples = 0u;
    uint64_t comparison_bootstrap_seed = 0u;
    uint32_t comparison_bootstrap_resamples = 0u;
    double alpha = 0.05;
    double regression_ratio_threshold = 1.15;
    double improvement_ratio_threshold = 0.87;
    uint64_t budget_ns = 0u;
    uint64_t per_op_timeout_ns = 0u;
    std::string schedule_sha256;
    std::string baseline_id;
    bool cpu_pinned = false;
    int32_t cpu_index = -1;
    std::string cpu_affinity;
    std::string environment_note;
    std::string noise_note;
    std::vector<CodecResult> codecs;          // sorted by id
    std::vector<CodecComparison> comparisons; // sorted by candidate id
    std::vector<std::string> notes;
    std::string canonical_json;
    std::string receipt_sha256;
};

// Canonical JSON of the receipt body (excludes canonical_json/receipt_sha256).
std::string canonical_json(const RunReceipt & receipt);
std::string compute_receipt_sha256(const RunReceipt & receipt);
void seal_receipt(RunReceipt & receipt);

struct Verification {
    bool ok = false;
    std::string status_token = "NODATA:not-verified";
    std::string reason;
};

Verification verify_receipt(const RunReceipt & receipt);

// Best-effort CPU affinity observation (Linux sched_getaffinity; otherwise
// "NODATA:affinity-unavailable"). Never a hard failure.
std::string cpu_affinity_note();

// Measures sorted codecs on a SYNTHETIC fixture in seeded shuffled rounds.
// Never throws on malformed input: returns a sealed typed receipt.
RunReceipt run_benchmark(const std::vector<CodecSpec> & codecs,
                         const TimingConfig & config = TimingConfig{});

} // namespace kvtiming
} // namespace cyber_llama
