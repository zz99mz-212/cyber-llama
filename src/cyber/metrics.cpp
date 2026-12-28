// Clean-room deterministic bounded metrics / telemetry registry (R228).
// Classical CPU scalar C++17 on the standard library only.
// No quantum algorithm, speedup or hardware claim; the fixture is synthetic.

#include "cyber_llama/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cyber_llama {
namespace metrics {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// --- small utilities --------------------------------------------------------

size_t clamp_size(size_t value, size_t lo, size_t hi) {
    return value < lo ? lo : (value > hi ? hi : value);
}

RegistryConfig sanitize_config(RegistryConfig cfg) {
    cfg.max_families = clamp_size(cfg.max_families, 1, kHardMaxFamilies);
    cfg.max_series_per_family = clamp_size(cfg.max_series_per_family, 1, kHardMaxSeriesPerFamily);
    cfg.max_total_series = clamp_size(cfg.max_total_series, 1, kHardMaxTotalSeries);
    cfg.max_labels_per_series = clamp_size(cfg.max_labels_per_series, 0, kHardMaxLabelsPerSeries);
    cfg.max_label_value_len = clamp_size(cfg.max_label_value_len, 1, kHardMaxLabelValueLen);
    cfg.max_name_len = clamp_size(cfg.max_name_len, 1, kHardMaxNameLen);
    return cfg;
}

std::string truncate_utf8(const std::string & value, size_t max_bytes) {
    if (value.size() <= max_bytes) {
        return value;
    }
    size_t end = max_bytes;
    // Never split a multi-byte UTF-8 sequence: back off continuation bytes.
    while (end > 0 && (static_cast<unsigned char>(value[end]) & 0xC0u) == 0x80u) {
        --end;
    }
    return value.substr(0, end);
}

std::string sanitize_help(const std::string & help) {
    std::string out;
    const size_t n = std::min(help.size(), kHardMaxHelpLen);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(help[i]);
        if (c == '\n') {
            out.push_back('\n');
        } else if (c < 0x20u || c == 0x7Fu) {
            out.push_back(' ');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return truncate_utf8(out, kHardMaxHelpLen);
}

std::string safe_token(const std::string & value) {
    std::string out;
    const size_t n = std::min<size_t>(value.size(), 64);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const char c = value[i];
        const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') || c == '_' || c == '-' ||
                          c == '.' || c == ':' || c == '/';
        out.push_back(keep ? c : '?');
    }
    return out;
}

std::string normalize_label_token(std::string name) {
    for (char & c : name) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        } else if (c == '-') {
            c = '_';
        }
    }
    return name;
}

bool ends_with(const std::string & value, const std::string & suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string join_limited(const std::vector<std::string> & items) {
    std::string out;
    const size_t n = std::min(items.size(), kHardMaxReasonItems);
    for (size_t i = 0; i < n; ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        out += safe_token(items[i]);
    }
    if (items.size() > n) {
        out += ",...+" + std::to_string(items.size() - n);
    }
    return out;
}

std::string hex4(unsigned value) {
    static const char digits[] = "0123456789abcdef";
    std::string out(4, '0');
    for (int i = 3; i >= 0; --i) {
        out[static_cast<size_t>(i)] = digits[value & 0xFu];
        value >>= 4;
    }
    return out;
}

std::string escape_json(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (const unsigned char c : value) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u";
                    out += hex4(static_cast<unsigned>(c));
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

// Adds a finite delta atomically. On overflow the stored value is unchanged
// and `overflow` is set (never a wrapped or infinite value).
bool atomic_add_finite(std::atomic<double> & target, double delta, bool & overflow) {
    overflow = false;
    double current = target.load(std::memory_order_relaxed);
    for (;;) {
        const double next = current + delta;
        if (!std::isfinite(next)) {
            overflow = true;
            return false;
        }
        if (target.compare_exchange_weak(current, next,
                                         std::memory_order_relaxed,
                                         std::memory_order_relaxed)) {
            return true;
        }
        // compare_exchange_weak leaves the observed value in `current`.
    }
}

std::string render_labels(const Labels & labels,
                          const char * extra_name = nullptr,
                          const std::string & extra_value = std::string()) {
    if (labels.empty() && extra_name == nullptr) {
        return std::string();
    }
    std::string out;
    out.push_back('{');
    bool first = true;
    for (const auto & kv : labels) {
        if (!first) {
            out.push_back(',');
        }
        first = false;
        out += kv.first;
        out += "=\"";
        out += escape_label_value(kv.second);
        out.push_back('"');
    }
    if (extra_name != nullptr) {
        if (!first) {
            out.push_back(',');
        }
        out += extra_name;
        out += "=\"";
        out += escape_label_value(extra_value);
        out.push_back('"');
    }
    out.push_back('}');
    return out;
}

std::string json_labels(const Labels & labels) {
    std::string out;
    out.push_back('{');
    for (size_t i = 0; i < labels.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        out.push_back('"');
        out += escape_json(labels[i].first);
        out += "\":\"";
        out += escape_json(labels[i].second);
        out.push_back('"');
    }
    out.push_back('}');
    return out;
}

bool aggregate_type(MetricType type) {
    return type == MetricType::Histogram || type == MetricType::Summary;
}

// --- registry storage -------------------------------------------------------

struct Series {
    Labels labels;   // canonical (sorted)
    std::string key; // length-prefixed canonical key

    std::atomic<double> value{0.0};
    std::atomic<uint64_t> count{0};
    std::atomic<double> sum{0.0};
    std::vector<std::atomic<uint64_t>> bucket_counts;

    mutable std::mutex sample_mu;
    std::vector<double> samples;
    size_t sample_head = 0;

    explicit Series(size_t buckets) : bucket_counts(buckets) {
        for (auto & bucket : bucket_counts) {
            bucket.store(0, std::memory_order_relaxed);
        }
    }

    void reset_values() {
        value.store(0.0, std::memory_order_relaxed);
        count.store(0, std::memory_order_relaxed);
        sum.store(0.0, std::memory_order_relaxed);
        for (auto & bucket : bucket_counts) {
            bucket.store(0, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lock(sample_mu);
        samples.clear();
        sample_head = 0;
    }
};

struct Family {
    std::string name;
    std::string help;
    MetricType type = MetricType::Counter;
    std::vector<std::string> allowed_labels;
    std::vector<double> buckets; // includes +Inf for histograms
    std::vector<double> quantiles;
    size_t max_samples = 512;
    std::vector<std::unique_ptr<Series>> series;
    std::unordered_map<std::string, size_t> index;

    Family(std::string family_name,
           std::string family_help,
           MetricType family_type,
           std::vector<std::string> labels,
           std::vector<double> bucket_bounds,
           std::vector<double> summary_quantiles,
           size_t summary_samples)
        : name(std::move(family_name)),
          help(std::move(family_help)),
          type(family_type),
          allowed_labels(std::move(labels)),
          buckets(std::move(bucket_bounds)),
          quantiles(std::move(summary_quantiles)),
          max_samples(summary_samples) {}
};

Result normalize_labels(const RegistryConfig & cfg,
                        const Family & family,
                        const Labels & input,
                        Labels & out,
                        std::string & key,
                        uint64_t & redacted,
                        uint64_t & truncated) {
    redacted = 0;
    truncated = 0;
    if (input.size() > cfg.max_labels_per_series) {
        return rejected("too-many-labels");
    }
    out.clear();
    out.reserve(input.size());
    std::unordered_set<std::string> seen;
    for (const auto & kv : input) {
        if (!valid_label_name(kv.first)) {
            return rejected("invalid-label-name");
        }
        if (!seen.insert(kv.first).second) {
            return rejected("duplicate-label:" + safe_token(kv.first));
        }
        if (!family.allowed_labels.empty() &&
            std::find(family.allowed_labels.begin(), family.allowed_labels.end(), kv.first) ==
                    family.allowed_labels.end()) {
            return rejected("label-not-allowed:" + safe_token(kv.first));
        }
        std::string value = kv.second;
        if (cfg.redact_secret_labels && is_secret_label_name(kv.first)) {
            value = "[redacted]";
            ++redacted;
        } else if (value.size() > cfg.max_label_value_len) {
            value = truncate_utf8(value, cfg.max_label_value_len);
            ++truncated;
        }
        out.emplace_back(kv.first, std::move(value));
    }
    std::sort(out.begin(), out.end(),
              [](const std::pair<std::string, std::string> & a,
                 const std::pair<std::string, std::string> & b) { return a.first < b.first; });
    key.clear();
    for (const auto & kv : out) {
        key += std::to_string(kv.first.size());
        key.push_back(':');
        key += kv.first;
        key.push_back('=');
        key += std::to_string(kv.second.size());
        key.push_back(':');
        key += kv.second;
        key.push_back(';');
    }
    return observed();
}

double nearest_rank(const std::vector<double> & sorted, double quantile) {
    if (sorted.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double raw = std::ceil(quantile * static_cast<double>(sorted.size()));
    size_t index = raw <= 1.0 ? 0 : static_cast<size_t>(raw) - 1;
    if (index >= sorted.size()) {
        index = sorted.size() - 1;
    }
    return sorted[index];
}

} // namespace

// --- public constants / helpers ---------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_note() noexcept {
    return "Classical CPU scalar prototype only; no quantum algorithm, speedup or hardware claim.";
}

bool atomic_double_lock_free() noexcept {
    return std::atomic<double>::is_always_lock_free;
}

const char * metric_type_name(MetricType type) noexcept {
    switch (type) {
        case MetricType::Counter:   return "counter";
        case MetricType::Gauge:     return "gauge";
        case MetricType::Histogram: return "histogram";
        case MetricType::Summary:   return "summary";
    }
    return "unknown";
}

const char * status_name(MetricsStatus status) noexcept {
    switch (status) {
        case MetricsStatus::Ok:       return "OBSERVED";
        case MetricsStatus::NoData:   return "NODATA";
        case MetricsStatus::Rejected: return "RED";
    }
    return "RED";
}

Result observed() {
    return Result{};
}

Result nodata(std::string reason) {
    if (reason.empty()) {
        reason = "unspecified";
    }
    Result result;
    result.status = MetricsStatus::NoData;
    result.reason = "NODATA:" + reason;
    return result;
}

Result rejected(std::string reason) {
    if (reason.empty()) {
        reason = "unspecified";
    }
    Result result;
    result.status = MetricsStatus::Rejected;
    result.reason = "RED:" + reason;
    return result;
}

bool valid_metric_name(const std::string & name) noexcept {
    if (name.empty()) {
        return false;
    }
    for (size_t i = 0; i < name.size(); ++i) {
        const char c = name[i];
        const bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        const bool digit = c >= '0' && c <= '9';
        if (i == 0) {
            if (!alpha && c != '_' && c != ':') {
                return false;
            }
        } else if (!alpha && !digit && c != '_' && c != ':') {
            return false;
        }
    }
    return true;
}

bool valid_label_name(const std::string & name) noexcept {
    if (name.empty() || (name.size() >= 2 && name[0] == '_' && name[1] == '_')) {
        return false;
    }
    for (size_t i = 0; i < name.size(); ++i) {
        const char c = name[i];
        const bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        const bool digit = c >= '0' && c <= '9';
        if (i == 0) {
            if (!alpha && c != '_') {
                return false;
            }
        } else if (!alpha && !digit && c != '_') {
            return false;
        }
    }
    return true;
}

std::string escape_label_value(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (const unsigned char c : value) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            default:
                if (c < 0x20u || c == 0x7Fu) {
                    out.push_back(' ');
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string escape_help_text(const std::string & help) {
    std::string out;
    out.reserve(help.size() + 8);
    for (const unsigned char c : help) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            default:
                if (c < 0x20u || c == 0x7Fu) {
                    out.push_back(' ');
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool is_secret_label_name(const std::string & name) noexcept {
    const std::string token = normalize_label_token(name);
    static const char * const exact[] = {
        "token",      "secret",      "password",   "passwd",
        "api_key",    "apikey",      "authorization", "auth",
        "credential", "credentials", "cookie",     "set_cookie",
        "private_key", "access_key", "session_key", "bearer",
    };
    for (const char * candidate : exact) {
        if (token == candidate) {
            return true;
        }
    }
    if (ends_with(token, "_token") || ends_with(token, "_secret") ||
        ends_with(token, "_password")) {
        return true;
    }
    return token.find("secret") != std::string::npos ||
           token.find("password") != std::string::npos ||
           token.find("credential") != std::string::npos;
}

std::string format_double(double value) {
    if (!std::isfinite(value)) {
        if (std::isnan(value)) {
            return "NaN";
        }
        return value > 0.0 ? "+Inf" : "-Inf";
    }
    if (value == 0.0) {
        return "0";
    }
    std::ostringstream os;
    os.imbue(std::locale::classic());
    if (std::fabs(value) < 1e15 && value == std::floor(value)) {
        os << std::fixed << std::setprecision(0) << value;
    } else {
        os << std::setprecision(17) << value;
    }
    return os.str();
}

// --- registry implementation ------------------------------------------------

struct Registry::Impl {
    RegistryConfig cfg;
    mutable std::mutex mu;
    std::vector<std::unique_ptr<Family>> families;
    std::unordered_map<std::string, size_t> family_index;
    size_t total_series = 0;

    std::atomic<uint64_t> updates_ok{0};
    std::atomic<uint64_t> updates_rejected{0};
    std::atomic<uint64_t> series_rejected{0};
    std::atomic<uint64_t> labels_redacted{0};
    std::atomic<uint64_t> label_values_truncated{0};
    std::atomic<uint64_t> numeric_overflows{0};

    Catalog catalog;
    bool has_catalog = false;

    explicit Impl(RegistryConfig config) : cfg(sanitize_config(config)) {}

    Family * find_family(const std::string & name) {
        const auto it = family_index.find(name);
        return it == family_index.end() ? nullptr : families[it->second].get();
    }

    const Family * find_family(const std::string & name) const {
        const auto it = family_index.find(name);
        return it == family_index.end() ? nullptr : families[it->second].get();
    }

    Result get_or_create_series(Family & family, const Labels & labels, Series *& out) {
        out = nullptr;
        Labels canonical;
        std::string key;
        uint64_t redacted = 0;
        uint64_t truncated = 0;
        const Result normalized = normalize_labels(cfg, family, labels, canonical, key,
                                                   redacted, truncated);
        if (redacted != 0) {
            labels_redacted.fetch_add(redacted, std::memory_order_relaxed);
        }
        if (truncated != 0) {
            label_values_truncated.fetch_add(truncated, std::memory_order_relaxed);
        }
        if (!normalized.ok()) {
            return normalized;
        }
        const auto it = family.index.find(key);
        if (it != family.index.end()) {
            out = family.series[it->second].get();
            return observed();
        }
        if (family.series.size() >= cfg.max_series_per_family) {
            series_rejected.fetch_add(1, std::memory_order_relaxed);
            return rejected("cardinality:family");
        }
        if (total_series >= cfg.max_total_series) {
            series_rejected.fetch_add(1, std::memory_order_relaxed);
            return rejected("cardinality:total");
        }
        auto series = std::make_unique<Series>(family.buckets.size());
        series->labels = std::move(canonical);
        series->key = key;
        out = series.get();
        family.index.emplace(key, family.series.size());
        family.series.push_back(std::move(series));
        ++total_series;
        return observed();
    }

    Result lookup_series(const Family & family, const Labels & labels, Series *& out) const {
        out = nullptr;
        Labels canonical;
        std::string key;
        uint64_t redacted = 0;
        uint64_t truncated = 0;
        const Result normalized = normalize_labels(cfg, family, labels, canonical, key,
                                                   redacted, truncated);
        if (!normalized.ok()) {
            return normalized;
        }
        const auto it = family.index.find(key);
        if (it == family.index.end()) {
            return nodata("series-not-found");
        }
        out = family.series[it->second].get();
        return observed();
    }

    Result resolve_for_update(const std::string & name, const Labels & labels,
                              MetricType expected, Series *& series) {
        Family * family = find_family(name);
        if (family == nullptr) {
            return nodata("unknown-metric");
        }
        if (family->type != expected) {
            return rejected(std::string("wrong-type:") + metric_type_name(family->type));
        }
        return get_or_create_series(*family, labels, series);
    }

    Result resolve_for_observe(const std::string & name, const Labels & labels,
                               Family *& family, Series *& series) {
        family = find_family(name);
        if (family == nullptr) {
            return nodata("unknown-metric");
        }
        if (family->type != MetricType::Histogram && family->type != MetricType::Summary) {
            return rejected(std::string("wrong-type:") + metric_type_name(family->type));
        }
        return get_or_create_series(*family, labels, series);
    }

    Result register_spec(const MetricSpec & spec) {
        if (!valid_metric_name(spec.name)) {
            return rejected("invalid-name");
        }
        if (spec.name.size() > cfg.max_name_len || spec.name.size() > kHardMaxNameLen) {
            return rejected("name-too-long");
        }
        if (family_index.find(spec.name) != family_index.end()) {
            return rejected("duplicate-family:" + safe_token(spec.name));
        }
        // Generated-suffix conflicts: histogram/summary own name_bucket/_sum/_count.
        static const char * const suffixes[] = {"_bucket", "_sum", "_count"};
        for (const char * suffix : suffixes) {
            const std::string suffix_str(suffix);
            if (aggregate_type(spec.type)) {
                if (family_index.find(spec.name + suffix_str) != family_index.end()) {
                    return rejected("suffix-conflict:" + safe_token(spec.name + suffix_str));
                }
            }
            if (ends_with(spec.name, suffix_str)) {
                const std::string base = spec.name.substr(0, spec.name.size() - suffix_str.size());
                const auto it = family_index.find(base);
                if (it != family_index.end() && aggregate_type(families[it->second]->type)) {
                    return rejected("suffix-conflict:" + safe_token(base));
                }
            }
        }
        if (spec.allowed_labels.size() > kHardMaxLabelsPerSeries) {
            return rejected("too-many-allowed-labels");
        }
        std::unordered_set<std::string> seen_labels;
        for (const auto & label : spec.allowed_labels) {
            if (!valid_label_name(label)) {
                return rejected("invalid-allowed-label:" + safe_token(label));
            }
            if (!seen_labels.insert(label).second) {
                return rejected("duplicate-allowed-label:" + safe_token(label));
            }
            if (spec.type == MetricType::Histogram && label == "le") {
                return rejected("reserved-label:le");
            }
            if (spec.type == MetricType::Summary && label == "quantile") {
                return rejected("reserved-label:quantile");
            }
        }

        std::vector<double> buckets;
        std::vector<double> quantiles;
        size_t max_samples = 512;
        if (spec.type == MetricType::Histogram) {
            if (spec.buckets.empty() || spec.buckets.size() > kHardMaxBuckets) {
                return rejected("invalid-buckets");
            }
            double previous = 0.0;
            for (size_t i = 0; i < spec.buckets.size(); ++i) {
                const double bound = spec.buckets[i];
                if (!std::isfinite(bound) || bound <= 0.0 || (i != 0 && bound <= previous)) {
                    return rejected("invalid-buckets");
                }
                previous = bound;
                buckets.push_back(bound);
            }
            buckets.push_back(kInf);
        } else if (spec.type == MetricType::Summary) {
            if (spec.quantiles.empty() || spec.quantiles.size() > kHardMaxQuantiles) {
                return rejected("invalid-quantiles");
            }
            double previous = 0.0;
            for (size_t i = 0; i < spec.quantiles.size(); ++i) {
                const double q = spec.quantiles[i];
                if (!std::isfinite(q) || q <= 0.0 || q >= 1.0 || (i != 0 && q <= previous)) {
                    return rejected("invalid-quantiles");
                }
                previous = q;
                quantiles.push_back(q);
            }
            max_samples = clamp_size(spec.max_samples, 1, kHardMaxSummarySamples);
        } else if (!spec.buckets.empty() || !spec.quantiles.empty()) {
            return rejected("unexpected-aggregate-config");
        }

        if (families.size() >= cfg.max_families) {
            return rejected("cardinality:families");
        }
        std::string help = sanitize_help(spec.help);
        auto family = std::make_unique<Family>(spec.name, std::move(help), spec.type,
                                               spec.allowed_labels, std::move(buckets),
                                               std::move(quantiles), max_samples);
        family_index.emplace(spec.name, families.size());
        families.push_back(std::move(family));
        return observed();
    }

    void reset_family(Family & family) {
        for (auto & series : family.series) {
            series->reset_values();
        }
    }
};

Registry::Registry(RegistryConfig config) : impl_(std::make_unique<Impl>(config)) {}

Registry::~Registry() = default;

Result Registry::register_metric(const MetricSpec & spec) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->register_spec(spec);
}

Result Registry::register_counter(const std::string & name, const std::string & help,
                                  std::vector<std::string> allowed_labels) {
    MetricSpec spec;
    spec.name = name;
    spec.help = help;
    spec.type = MetricType::Counter;
    spec.allowed_labels = std::move(allowed_labels);
    return register_metric(spec);
}

Result Registry::register_gauge(const std::string & name, const std::string & help,
                                std::vector<std::string> allowed_labels) {
    MetricSpec spec;
    spec.name = name;
    spec.help = help;
    spec.type = MetricType::Gauge;
    spec.allowed_labels = std::move(allowed_labels);
    return register_metric(spec);
}

Result Registry::register_histogram(const std::string & name, const std::string & help,
                                    std::vector<double> buckets) {
    MetricSpec spec;
    spec.name = name;
    spec.help = help;
    spec.type = MetricType::Histogram;
    spec.buckets = std::move(buckets);
    return register_metric(spec);
}

Result Registry::register_summary(const std::string & name, const std::string & help,
                                  std::vector<double> quantiles, size_t max_samples) {
    MetricSpec spec;
    spec.name = name;
    spec.help = help;
    spec.type = MetricType::Summary;
    spec.quantiles = std::move(quantiles);
    spec.max_samples = max_samples;
    return register_metric(spec);
}

Result Registry::inc(const std::string & name, const Labels & labels, double by) {
    if (!std::isfinite(by) || by < 0.0) {
        impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
        return rejected("invalid-increment");
    }
    Series * series = nullptr;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        const Result resolved = impl_->resolve_for_update(name, labels, MetricType::Counter, series);
        if (!resolved.ok()) {
            impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
            return resolved;
        }
    }
    bool overflow = false;
    atomic_add_finite(series->value, by, overflow);
    if (overflow) {
        impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
        impl_->numeric_overflows.fetch_add(1, std::memory_order_relaxed);
        return rejected("overflow");
    }
    impl_->updates_ok.fetch_add(1, std::memory_order_relaxed);
    return observed();
}

Result Registry::set(const std::string & name, const Labels & labels, double value) {
    if (!std::isfinite(value)) {
        impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
        return rejected("non-finite-value");
    }
    Series * series = nullptr;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        const Result resolved = impl_->resolve_for_update(name, labels, MetricType::Gauge, series);
        if (!resolved.ok()) {
            impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
            return resolved;
        }
    }
    series->value.store(value, std::memory_order_relaxed);
    impl_->updates_ok.fetch_add(1, std::memory_order_relaxed);
    return observed();
}

Result Registry::add(const std::string & name, const Labels & labels, double delta) {
    if (!std::isfinite(delta)) {
        impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
        return rejected("non-finite-value");
    }
    Series * series = nullptr;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        const Result resolved = impl_->resolve_for_update(name, labels, MetricType::Gauge, series);
        if (!resolved.ok()) {
            impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
            return resolved;
        }
    }
    bool overflow = false;
    atomic_add_finite(series->value, delta, overflow);
    if (overflow) {
        impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
        impl_->numeric_overflows.fetch_add(1, std::memory_order_relaxed);
        return rejected("overflow");
    }
    impl_->updates_ok.fetch_add(1, std::memory_order_relaxed);
    return observed();
}

Result Registry::observe(const std::string & name, const Labels & labels, double value) {
    if (!std::isfinite(value)) {
        impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
        return rejected("non-finite-observation");
    }
    Family * family = nullptr;
    Series * series = nullptr;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        const Result resolved = impl_->resolve_for_observe(name, labels, family, series);
        if (!resolved.ok()) {
            impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
            return resolved;
        }
    }
    bool overflow = false;
    atomic_add_finite(series->sum, value, overflow);
    if (overflow) {
        impl_->updates_rejected.fetch_add(1, std::memory_order_relaxed);
        impl_->numeric_overflows.fetch_add(1, std::memory_order_relaxed);
        return rejected("overflow");
    }
    series->count.fetch_add(1, std::memory_order_relaxed);
    if (family->type == MetricType::Histogram) {
        const auto it = std::lower_bound(family->buckets.begin(), family->buckets.end(), value);
        const size_t index = static_cast<size_t>(it - family->buckets.begin());
        if (index < series->bucket_counts.size()) {
            series->bucket_counts[index].fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        std::lock_guard<std::mutex> lock(series->sample_mu);
        if (series->samples.size() < family->max_samples) {
            series->samples.push_back(value);
        } else {
            series->samples[series->sample_head] = value;
            series->sample_head = (series->sample_head + 1) % family->max_samples;
        }
    }
    impl_->updates_ok.fetch_add(1, std::memory_order_relaxed);
    return observed();
}

Result Registry::reset() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    for (auto & family : impl_->families) {
        impl_->reset_family(*family);
    }
    return observed();
}

Result Registry::reset(const std::string & name) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    Family * family = impl_->find_family(name);
    if (family == nullptr) {
        return nodata("unknown-metric");
    }
    impl_->reset_family(*family);
    return observed();
}

Snapshot Registry::snapshot() const {
    Snapshot snapshot;
    std::lock_guard<std::mutex> lock(impl_->mu);
    snapshot.families.reserve(impl_->families.size());
    for (const auto & family_ptr : impl_->families) {
        const Family & family = *family_ptr;
        FamilySnapshot family_snapshot;
        family_snapshot.name = family.name;
        family_snapshot.help = family.help;
        family_snapshot.type = family.type;
        family_snapshot.series.reserve(family.series.size());
        for (const auto & series_ptr : family.series) {
            const Series & series = *series_ptr;
            SeriesSnapshot series_snapshot;
            series_snapshot.labels = series.labels;
            series_snapshot.value = series.value.load(std::memory_order_relaxed);
            series_snapshot.count = series.count.load(std::memory_order_relaxed);
            series_snapshot.sum = series.sum.load(std::memory_order_relaxed);
            if (family.type == MetricType::Histogram) {
                uint64_t cumulative = 0;
                series_snapshot.buckets.reserve(family.buckets.size());
                for (size_t i = 0; i < family.buckets.size(); ++i) {
                    cumulative += series.bucket_counts[i].load(std::memory_order_relaxed);
                    series_snapshot.buckets.push_back(BucketSnapshot{family.buckets[i], cumulative});
                }
            } else if (family.type == MetricType::Summary) {
                std::vector<double> samples;
                {
                    std::lock_guard<std::mutex> sample_lock(series.sample_mu);
                    samples = series.samples;
                }
                std::sort(samples.begin(), samples.end());
                series_snapshot.quantiles.reserve(family.quantiles.size());
                for (const double q : family.quantiles) {
                    QuantileSnapshot quantile;
                    quantile.quantile = q;
                    if (!samples.empty()) {
                        quantile.present = true;
                        quantile.value = nearest_rank(samples, q);
                    }
                    series_snapshot.quantiles.push_back(quantile);
                }
            }
            family_snapshot.series.push_back(std::move(series_snapshot));
        }
        std::sort(family_snapshot.series.begin(), family_snapshot.series.end(),
                  [](const SeriesSnapshot & a, const SeriesSnapshot & b) {
                      return a.labels < b.labels;
                  });
        snapshot.families.push_back(std::move(family_snapshot));
    }
    std::sort(snapshot.families.begin(), snapshot.families.end(),
              [](const FamilySnapshot & a, const FamilySnapshot & b) { return a.name < b.name; });
    snapshot.stats.families = snapshot.families.size();
    snapshot.stats.series = impl_->total_series;
    snapshot.stats.updates_ok = impl_->updates_ok.load(std::memory_order_relaxed);
    snapshot.stats.updates_rejected = impl_->updates_rejected.load(std::memory_order_relaxed);
    snapshot.stats.series_rejected = impl_->series_rejected.load(std::memory_order_relaxed);
    snapshot.stats.labels_redacted = impl_->labels_redacted.load(std::memory_order_relaxed);
    snapshot.stats.label_values_truncated =
            impl_->label_values_truncated.load(std::memory_order_relaxed);
    snapshot.stats.numeric_overflows = impl_->numeric_overflows.load(std::memory_order_relaxed);
    return snapshot;
}

Result Registry::scrape_prometheus(std::string & out) const {
    const Snapshot snapshot = this->snapshot();
    std::string text;
    for (const auto & family : snapshot.families) {
        text += "# HELP ";
        text += family.name;
        text.push_back(' ');
        text += escape_help_text(family.help);
        text.push_back('\n');
        text += "# TYPE ";
        text += family.name;
        text.push_back(' ');
        text += metric_type_name(family.type);
        text.push_back('\n');
        for (const auto & series : family.series) {
            switch (family.type) {
                case MetricType::Counter:
                case MetricType::Gauge:
                    text += family.name;
                    text += render_labels(series.labels);
                    text.push_back(' ');
                    text += format_double(series.value);
                    text.push_back('\n');
                    break;
                case MetricType::Histogram:
                    for (const auto & bucket : series.buckets) {
                        text += family.name;
                        text += "_bucket";
                        text += render_labels(series.labels, "le", format_double(bucket.upper_bound));
                        text.push_back(' ');
                        text += std::to_string(bucket.cumulative);
                        text.push_back('\n');
                    }
                    text += family.name;
                    text += "_sum";
                    text += render_labels(series.labels);
                    text.push_back(' ');
                    text += format_double(series.sum);
                    text.push_back('\n');
                    text += family.name;
                    text += "_count";
                    text += render_labels(series.labels);
                    text.push_back(' ');
                    text += std::to_string(series.count);
                    text.push_back('\n');
                    break;
                case MetricType::Summary:
                    for (const auto & quantile : series.quantiles) {
                        if (!quantile.present) {
                            continue; // typed absence: no fabricated value line
                        }
                        text += family.name;
                        text += render_labels(series.labels, "quantile",
                                              format_double(quantile.quantile));
                        text.push_back(' ');
                        text += format_double(quantile.value);
                        text.push_back('\n');
                    }
                    text += family.name;
                    text += "_sum";
                    text += render_labels(series.labels);
                    text.push_back(' ');
                    text += format_double(series.sum);
                    text.push_back('\n');
                    text += family.name;
                    text += "_count";
                    text += render_labels(series.labels);
                    text.push_back(' ');
                    text += std::to_string(series.count);
                    text.push_back('\n');
                    break;
            }
        }
    }
    out = std::move(text);
    return observed();
}

Result Registry::scrape_json(std::string & out) const {
    const Snapshot snapshot = this->snapshot();
    std::string json;
    json += "{\"schema\":\"cyber_llama.metrics.v1\",\"execution_class\":\"";
    json += escape_json(execution_class());
    json += "\",\"families\":[";
    for (size_t fi = 0; fi < snapshot.families.size(); ++fi) {
        const FamilySnapshot & family = snapshot.families[fi];
        if (fi != 0) {
            json.push_back(',');
        }
        json += "{\"name\":\"";
        json += escape_json(family.name);
        json += "\",\"help\":\"";
        json += escape_json(family.help);
        json += "\",\"type\":\"";
        json += metric_type_name(family.type);
        json += "\",\"series\":[";
        for (size_t si = 0; si < family.series.size(); ++si) {
            const SeriesSnapshot & series = family.series[si];
            if (si != 0) {
                json.push_back(',');
            }
            json += "{\"labels\":";
            json += json_labels(series.labels);
            json += ",\"value\":";
            json += format_double(series.value);
            json += ",\"count\":";
            json += std::to_string(series.count);
            json += ",\"sum\":";
            json += format_double(series.sum);
            if (!series.buckets.empty()) {
                json += ",\"buckets\":[";
                for (size_t bi = 0; bi < series.buckets.size(); ++bi) {
                    if (bi != 0) {
                        json.push_back(',');
                    }
                    json += "{\"le\":";
                    if (std::isfinite(series.buckets[bi].upper_bound)) {
                        json += format_double(series.buckets[bi].upper_bound);
                    } else {
                        json += "\"+Inf\"";
                    }
                    json += ",\"count\":";
                    json += std::to_string(series.buckets[bi].cumulative);
                    json.push_back('}');
                }
                json.push_back(']');
            }
            if (!series.quantiles.empty()) {
                json += ",\"quantiles\":[";
                bool first = true;
                for (const auto & quantile : series.quantiles) {
                    if (!quantile.present) {
                        continue;
                    }
                    if (!first) {
                        json.push_back(',');
                    }
                    first = false;
                    json += "{\"q\":";
                    json += format_double(quantile.quantile);
                    json += ",\"value\":";
                    json += format_double(quantile.value);
                    json.push_back('}');
                }
                json.push_back(']');
            }
            json.push_back('}');
        }
        json += "]}";
    }
    json += "],\"stats\":{\"families\":";
    json += std::to_string(snapshot.stats.families);
    json += ",\"series\":";
    json += std::to_string(snapshot.stats.series);
    json += ",\"updates_ok\":";
    json += std::to_string(snapshot.stats.updates_ok);
    json += ",\"updates_rejected\":";
    json += std::to_string(snapshot.stats.updates_rejected);
    json += ",\"series_rejected\":";
    json += std::to_string(snapshot.stats.series_rejected);
    json += ",\"labels_redacted\":";
    json += std::to_string(snapshot.stats.labels_redacted);
    json += ",\"label_values_truncated\":";
    json += std::to_string(snapshot.stats.label_values_truncated);
    json += ",\"numeric_overflows\":";
    json += std::to_string(snapshot.stats.numeric_overflows);
    json += "}}";
    out = std::move(json);
    return observed();
}

Result Registry::histogram_quantile(const std::string & name, const Labels & labels,
                                    double q, double & out) const {
    if (!std::isfinite(q) || q < 0.0 || q > 1.0) {
        return rejected("invalid-quantile");
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    const Family * family = impl_->find_family(name);
    if (family == nullptr) {
        return nodata("unknown-metric");
    }
    if (family->type != MetricType::Histogram) {
        return rejected("wrong-type");
    }
    Series * series = nullptr;
    const Result found = impl_->lookup_series(*family, labels, series);
    if (!found.ok()) {
        return found;
    }
    uint64_t total = 0;
    for (size_t i = 0; i < family->buckets.size(); ++i) {
        total += series->bucket_counts[i].load(std::memory_order_relaxed);
    }
    if (total == 0) {
        return nodata("no-observations");
    }
    if (q == 0.0) {
        out = 0.0;
        return observed();
    }
    const double rank = q * static_cast<double>(total);
    uint64_t previous = 0;
    double lower = 0.0;
    for (size_t i = 0; i < family->buckets.size(); ++i) {
        const uint64_t cumulative = previous + series->bucket_counts[i].load(std::memory_order_relaxed);
        if (static_cast<double>(cumulative) >= rank) {
            if (!std::isfinite(family->buckets[i])) {
                return nodata("infinite-bucket");
            }
            if (cumulative == previous) {
                out = family->buckets[i];
                return observed();
            }
            const double fraction = (rank - static_cast<double>(previous)) /
                                    static_cast<double>(cumulative - previous);
            out = lower + (family->buckets[i] - lower) * fraction;
            return observed();
        }
        previous = cumulative;
        lower = family->buckets[i];
    }
    return nodata("infinite-bucket");
}

Result Registry::register_catalog(const Catalog & catalog) {
    std::unordered_set<std::string> names;
    for (const auto & entry : catalog.entries) {
        if (!valid_metric_name(entry.name) || entry.name.size() > kHardMaxNameLen) {
            return rejected("catalog-invalid-name:" + safe_token(entry.name));
        }
        if (!names.insert(entry.name).second) {
            return rejected("catalog-duplicate:" + safe_token(entry.name));
        }
        const int32_t type_id = static_cast<int32_t>(entry.type);
        if (type_id < 0 || type_id > 3) {
            return rejected("catalog-invalid-type:" + safe_token(entry.name));
        }
        for (const auto & label : entry.required_labels) {
            if (!valid_label_name(label)) {
                return rejected("catalog-invalid-label:" + safe_token(entry.name));
            }
        }
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->catalog = catalog;
    impl_->has_catalog = true;
    return observed();
}

CatalogCheck Registry::check_catalog() const {
    CatalogCheck check;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->has_catalog) {
        check.status = MetricsStatus::NoData;
        check.reason = "NODATA:catalog-not-registered";
        return check;
    }
    for (const auto & entry : impl_->catalog.entries) {
        if (!entry.required) {
            continue;
        }
        const Family * family = impl_->find_family(entry.name);
        if (family == nullptr) {
            check.missing.push_back(entry.name);
            continue;
        }
        if (family->type != entry.type) {
            check.mismatched.push_back(entry.name + ":type");
            continue;
        }
        for (const auto & label : entry.required_labels) {
            if (!family->allowed_labels.empty() &&
                std::find(family->allowed_labels.begin(), family->allowed_labels.end(), label) ==
                        family->allowed_labels.end()) {
                check.mismatched.push_back(entry.name + ":label:" + label);
            }
        }
    }
    if (!check.mismatched.empty()) {
        check.status = MetricsStatus::Rejected;
        check.reason = "RED:type-mismatch:" + join_limited(check.mismatched);
    } else if (!check.missing.empty()) {
        check.status = MetricsStatus::NoData;
        check.reason = "NODATA:missing-required:" + join_limited(check.missing);
    } else {
        check.status = MetricsStatus::Ok;
        check.reason = "OBSERVED";
    }
    return check;
}

Catalog default_nextgen_catalog() {
    Catalog catalog;
    catalog.version = "nextgen-1";
    auto add = [&catalog](const char * name, MetricType type,
                         std::vector<std::string> labels = {}) {
        CatalogEntry entry;
        entry.name = name;
        entry.type = type;
        entry.required_labels = std::move(labels);
        entry.required = true;
        catalog.entries.push_back(std::move(entry));
    };
    add("cyber_llama_nextgen_requests_total", MetricType::Counter);
    add("cyber_llama_nextgen_tokens_total", MetricType::Counter);
    add("cyber_llama_nextgen_latency_seconds", MetricType::Histogram);
    add("cyber_llama_kv_cache_bytes", MetricType::Gauge);
    add("cyber_llama_kv_pages_resident", MetricType::Gauge);
    add("cyber_llama_kv_compression_ratio", MetricType::Gauge);
    add("cyber_llama_scheduler_queue_depth", MetricType::Gauge);
    add("cyber_llama_scheduler_dispatches_total", MetricType::Counter);
    add("cyber_llama_sleep_cycles_total", MetricType::Counter);
    add("cyber_llama_adaptive_halt_decisions_total", MetricType::Counter);
    add("cyber_llama_dola_layer_skips_total", MetricType::Counter);
    add("cyber_llama_codec_encode_seconds", MetricType::Histogram);
    add("cyber_llama_codec_compression_ratio", MetricType::Gauge);
    add("cyber_llama_codec_roundtrip_failures_total", MetricType::Counter);
    return catalog;
}

} // namespace metrics
} // namespace cyber_llama
