#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic bounded metrics / telemetry registry (R228).
//
// Purely CLASSICAL CPU, deterministic scalar C++17 on the standard library
// only. No quantum algorithm, quantum speedup or hardware claim is made.
//
// Purpose: a process-local registry for cyber-llama nextgen / KV / scheduler /
// sleep / adaptive / DoLa / codec telemetry with:
//   * counters, gauges, histograms and summaries;
//   * bounded families, series cardinality, label sets, label/value lengths
//     and bounded summary sample rings (every limit is clamped to a hard max);
//   * Prometheus-style name/label validation, label-value escaping and
//     secret-label redaction before anything is stored;
//   * lock-free atomic numeric updates (mutex only guards registry structure),
//     so concurrent increments are never lost;
//   * deterministic, sorted snapshot, Prometheus text exposition and JSON;
//   * histogram buckets / bucket quantiles and bounded summary percentiles;
//   * reset (per family or whole registry) without losing registrations;
//   * duplicate / suffix / type registration conflicts fail closed;
//   * an optional expected-metric catalog: a required metric that is not
//     registered is reported as typed NODATA by check_catalog(), never as a
//     fabricated zero.
//
// Typed reasons follow the repository convention:
//   Ok       -> "OBSERVED"
//   NoData   -> "NODATA:<reason>"
//   Rejected -> "RED:<reason>"
//
// Integration seams (no call path is wired here; this is a prototype):
//   * server /metrics endpoint  -> Registry::scrape_prometheus()
//   * self-check                -> Registry::check_catalog()
//   * result receipts           -> Registry::scrape_json() (canonical order)
//
// Limitations: process-local only (no push gateway / remote write / exemplars),
// summary percentiles are over the bounded recent-sample ring only, histogram
// quantiles are linear interpolation over bucket bounds, and the registry must
// outlive every thread that updates it.
// -----------------------------------------------------------------------------

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace metrics {

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope statement for audits / receipts.
const char * scope_note() noexcept;
// Whether std::atomic<double> is lock-free on this build (informational).
bool atomic_double_lock_free() noexcept;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class MetricType : int32_t {
    Counter = 0,
    Gauge = 1,
    Histogram = 2,
    Summary = 3,
};

const char * metric_type_name(MetricType type) noexcept;

enum class MetricsStatus : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(MetricsStatus status) noexcept;

struct Result {
    MetricsStatus status = MetricsStatus::Ok;
    std::string reason = "OBSERVED";

    bool ok() const noexcept { return status == MetricsStatus::Ok; }
};

Result observed();
Result nodata(std::string reason);
Result rejected(std::string reason);

// -----------------------------------------------------------------------------
// Hard bounds (configuration is clamped to these)
// -----------------------------------------------------------------------------

inline constexpr size_t kHardMaxNameLen = 200;
inline constexpr size_t kHardMaxHelpLen = 1024;
inline constexpr size_t kHardMaxLabelValueLen = 1024;
inline constexpr size_t kHardMaxLabelsPerSeries = 16;
inline constexpr size_t kHardMaxFamilies = 4096;
inline constexpr size_t kHardMaxSeriesPerFamily = 4096;
inline constexpr size_t kHardMaxTotalSeries = 1u << 16;
inline constexpr size_t kHardMaxBuckets = 64;
inline constexpr size_t kHardMaxQuantiles = 16;
inline constexpr size_t kHardMaxSummarySamples = 4096;
inline constexpr size_t kHardMaxReasonItems = 8;

// -----------------------------------------------------------------------------
// Labels / validation / sanitization
// -----------------------------------------------------------------------------

// A label set in caller order; duplicates are rejected, storage canonicalizes
// it by sorting on the label name.
using Labels = std::vector<std::pair<std::string, std::string>>;

// Prometheus-style syntax checks (ASCII only):
//   metric name: [a-zA-Z_:][a-zA-Z0-9_:]*
//   label name : [a-zA-Z_][a-zA-Z0-9_]* and not starting with "__"
bool valid_metric_name(const std::string & name) noexcept;
bool valid_label_name(const std::string & name) noexcept;

// Escapes a label value for the Prometheus text format: '\\' -> "\\\\",
// '"' -> "\\\"", '\n' -> "\\n"; other control bytes become a single space.
// Never returns a raw newline or quote.
std::string escape_label_value(const std::string & value);

// Escapes help text: '\\' -> "\\\\", '\n' -> "\\n"; other control -> space.
std::string escape_help_text(const std::string & help);

// True for label names that conventionally carry credentials. Such values are
// replaced by "[redacted]" before storage when redaction is enabled.
bool is_secret_label_name(const std::string & name) noexcept;

// Deterministic, locale-independent double formatting (classic locale).
// Integral magnitudes below 1e15 are printed as integers.
std::string format_double(double value);

// -----------------------------------------------------------------------------
// Registry configuration and metric specification
// -----------------------------------------------------------------------------

struct RegistryConfig {
    size_t max_families = 512;
    size_t max_series_per_family = 128;
    size_t max_total_series = 8192;
    size_t max_labels_per_series = 8;
    size_t max_label_value_len = 128;
    size_t max_name_len = 128;
    bool redact_secret_labels = true;
};

struct MetricSpec {
    std::string name;
    std::string help;
    MetricType type = MetricType::Counter;
    // Empty means "any valid label name"; otherwise labels must be a subset.
    std::vector<std::string> allowed_labels;
    // Histogram upper bounds (finite, strictly increasing, > 0). +Inf is
    // appended internally and is never stored in this field.
    std::vector<double> buckets;
    // Summary quantiles, each in (0, 1), strictly increasing.
    std::vector<double> quantiles;
    // Bounded summary sample ring; percentiles cover only these samples.
    size_t max_samples = 512;
};

// -----------------------------------------------------------------------------
// Snapshot (deterministic sorted order)
// -----------------------------------------------------------------------------

struct BucketSnapshot {
    double upper_bound = 0.0;   // +Inf is represented as infinity
    uint64_t cumulative = 0;    // observations <= upper_bound
};

struct QuantileSnapshot {
    double quantile = 0.0;
    double value = 0.0;
    bool present = false;      // false is typed absence, never a zero
};

struct SeriesSnapshot {
    Labels labels;             // canonical (sorted) order
    double value = 0.0;        // counter / gauge
    uint64_t count = 0;        // histogram / summary observation count
    double sum = 0.0;          // histogram / summary sum
    std::vector<BucketSnapshot> buckets;
    std::vector<QuantileSnapshot> quantiles;
};

struct FamilySnapshot {
    std::string name;
    std::string help;
    MetricType type = MetricType::Counter;
    std::vector<SeriesSnapshot> series;
};

struct RegistryStats {
    uint64_t families = 0;
    uint64_t series = 0;
    uint64_t updates_ok = 0;
    uint64_t updates_rejected = 0;
    uint64_t series_rejected = 0;
    uint64_t labels_redacted = 0;
    uint64_t label_values_truncated = 0;
    uint64_t numeric_overflows = 0;
};

struct Snapshot {
    std::vector<FamilySnapshot> families;
    RegistryStats stats;
};

// -----------------------------------------------------------------------------
// Expected-metric catalog (missing required metric -> typed NODATA)
// -----------------------------------------------------------------------------

struct CatalogEntry {
    std::string name;
    MetricType type = MetricType::Counter;
    std::vector<std::string> required_labels;
    bool required = true;
};

struct Catalog {
    std::string version = "1";
    std::vector<CatalogEntry> entries;
};

struct CatalogCheck {
    MetricsStatus status = MetricsStatus::Ok;
    std::string reason = "OBSERVED";
    std::vector<std::string> missing;    // required, not registered
    std::vector<std::string> mismatched; // registered with wrong type/labels

    bool ok() const noexcept { return status == MetricsStatus::Ok; }
};

// Default expected set for nextgen / KV / scheduler / sleep / adaptive / DoLa /
// codec telemetry. All names are prefixed with "cyber_llama_" to avoid ABI or
// lane collisions.
Catalog default_nextgen_catalog();

// -----------------------------------------------------------------------------
// Registry
// -----------------------------------------------------------------------------

class Registry {
public:
    explicit Registry(RegistryConfig config = RegistryConfig());
    ~Registry();

    Registry(const Registry &) = delete;
    Registry & operator=(const Registry &) = delete;

    // Registration. A duplicate family name (any type), a generated-suffix
    // collision (histogram "x" vs counter "x_count"/"x_sum"/"x_bucket"), an
    // invalid spec or a family/cardinality limit is rejected (RED).
    Result register_metric(const MetricSpec & spec);
    Result register_counter(const std::string & name,
                            const std::string & help = "",
                            std::vector<std::string> allowed_labels = {});
    Result register_gauge(const std::string & name,
                          const std::string & help = "",
                          std::vector<std::string> allowed_labels = {});
    Result register_histogram(const std::string & name,
                              const std::string & help,
                              std::vector<double> buckets);
    Result register_summary(const std::string & name,
                            const std::string & help,
                            std::vector<double> quantiles,
                            size_t max_samples = 512);

    // Updates. Labels are validated, sanitized and redacted before storage.
    // A counter increment must be finite and >= 0; a gauge set/add and an
    // observation must be finite. Unknown names are NODATA, not a new metric.
    Result inc(const std::string & name, const Labels & labels = {}, double by = 1.0);
    Result set(const std::string & name, const Labels & labels, double value);
    Result add(const std::string & name, const Labels & labels, double delta);
    Result observe(const std::string & name, const Labels & labels, double value);

    // Zero all values but keep every registration (series are retained so the
    // cardinality and exposition order stay stable).
    Result reset();
    Result reset(const std::string & name);

    // Deterministic reads.
    Snapshot snapshot() const;
    Result scrape_prometheus(std::string & out) const;
    Result scrape_json(std::string & out) const;

    // Bucket-based quantile for a histogram series (linear interpolation).
    // q outside [0, 1] is RED; no observations or a quantile that falls in the
    // +Inf bucket is typed NODATA (the value is left untouched).
    Result histogram_quantile(const std::string & name, const Labels & labels,
                              double q, double & out) const;

    // Catalog lifecycle. check_catalog() returns NODATA:catalog-not-registered
    // before register_catalog() is called.
    Result register_catalog(const Catalog & catalog);
    CatalogCheck check_catalog() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metrics
} // namespace cyber_llama
