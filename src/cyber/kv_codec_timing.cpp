// R258 clean-room deterministic CPU timing/statistics harness for KV codecs.
// Classical CPU only; C++17 standard library (+ optional POSIX affinity query).
// All fixtures are SYNTHETIC; see the header for the honesty/scope statement.

#include "cyber_llama/kv_codec_timing.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace cyber_llama {
namespace kvtiming {

// =============================================================================
// Metadata
// =============================================================================

const char * execution_class() noexcept {
    return "classical-cpu-deterministic-timing-harness";
}

const char * scope_note() noexcept {
    return "SYNTHETIC fixture timing of caller-supplied codec callbacks on "
           "classical CPU; not a model-quality, production-throughput, GPU or "
           "quantum claim";
}

const char * fixture_label() noexcept { return "SYNTHETIC"; }

const char * classical_note() noexcept {
    return "classical scalar CPU timing/statistics only; no quantum speedup "
           "or physical-spacetime claim";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok:
        return "Ok";
    case Status::NoData:
        return "NoData";
    case Status::Rejected:
        return "Rejected";
    }
    return "Unknown";
}

namespace {

bool starts_with(const std::string & s, const char * prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool finite_nonneg(double v) { return std::isfinite(v) && v >= 0.0; }

bool valid_confidence(double c) {
    return std::isfinite(c) && c > 0.0 && c < 1.0;
}

// =============================================================================
// SHA-256 (self-contained; no external dependency)
// =============================================================================

constexpr uint32_t kSha256K[64] = {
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

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

class Sha256 {
  public:
    Sha256() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
    }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0) {
            return;
        }
        total_bytes_ += static_cast<uint64_t>(len);
        size_t i = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64u - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (i + 64u <= len) {
            compress(data + i);
            i += 64u;
        }
        if (i < len) {
            buf_len_ = len - i;
            std::memcpy(buf_, data + i, buf_len_);
        }
    }

    std::string hex() {
        const uint64_t bits = total_bytes_ * 8u;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        uint8_t zero = 0x00u;
        while (buf_len_ != 56u) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8);
        static const char * kHex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(kHex[(h_[i] >> shift) & 0xfu]);
            }
        }
        return out;
    }

  private:
    void compress(const uint8_t * block) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8];
    uint8_t buf_[64];
    size_t buf_len_ = 0;
    uint64_t total_bytes_ = 0;
};

// =============================================================================
// JSON helpers
// =============================================================================

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x",
                              static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

std::string json_double(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    if (v == 0.0) {
        v = 0.0; // normalize -0
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

class ObjWriter {
  public:
    explicit ObjWriter(std::string & out, const char * key = nullptr)
        : out_(out) {
        if (key != nullptr) {
            out_ += '"';
            out_ += key;
            out_ += "\":";
        }
        out_ += '{';
    }
    void sep() {
        if (!first_) {
            out_ += ',';
        }
        first_ = false;
    }
    void str(const char * k, const std::string & v) {
        sep();
        out_ += '"';
        out_ += k;
        out_ += "\":";
        out_ += json_escape(v);
    }
    void u64(const char * k, uint64_t v) {
        sep();
        out_ += '"';
        out_ += k;
        out_ += "\":";
        out_ += std::to_string(v);
    }
    void i64(const char * k, int64_t v) {
        sep();
        out_ += '"';
        out_ += k;
        out_ += "\":";
        out_ += std::to_string(v);
    }
    void boolean(const char * k, bool v) {
        sep();
        out_ += '"';
        out_ += k;
        out_ += "\":";
        out_ += v ? "true" : "false";
    }
    void dbl(const char * k, double v) {
        sep();
        out_ += '"';
        out_ += k;
        out_ += "\":";
        out_ += json_double(v);
    }
    void raw(const char * k, const std::string & json) {
        sep();
        out_ += '"';
        out_ += k;
        out_ += "\":";
        out_ += json;
    }
    void close() { out_ += '}'; }

  private:
    std::string & out_;
    bool first_ = true;
};

template <typename Fn>
std::string json_array(Fn fn, size_t count) {
    std::string out;
    out.push_back('[');
    for (size_t i = 0; i < count; ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        fn(out, i);
    }
    out.push_back(']');
    return out;
}

std::string json_double_array(const std::vector<double> & values) {
    return json_array(
        [&](std::string & out, size_t i) { out += json_double(values[i]); },
        values.size());
}

std::string json_string_array(const std::vector<std::string> & values) {
    return json_array(
        [&](std::string & out, size_t i) { out += json_escape(values[i]); },
        values.size());
}

// =============================================================================
// Statistics helpers
// =============================================================================

double percentile_sorted(const std::vector<double> & sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1u) {
        return sorted[0];
    }
    if (p <= 0.0) {
        return sorted.front();
    }
    if (p >= 1.0) {
        return sorted.back();
    }
    const double pos = p * static_cast<double>(sorted.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(sorted.size() - 1u,
                               static_cast<size_t>(std::ceil(pos)));
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

double median_sorted(const std::vector<double> & sorted) {
    return percentile_sorted(sorted, 0.5);
}

void fill_warmup_summary(OpTiming & op) {
    if (op.warmup_samples_ns.empty()) {
        op.warmup_defined = false;
        return;
    }
    std::vector<double> sorted = op.warmup_samples_ns;
    for (double v : sorted) {
        if (!finite_nonneg(v)) {
            op.warmup_defined = false;
            return;
        }
    }
    std::sort(sorted.begin(), sorted.end());
    op.warmup_first_ns = op.warmup_samples_ns.front();
    op.warmup_median_ns = median_sorted(sorted);
    op.warmup_defined = finite_nonneg(op.warmup_first_ns) &&
                        finite_nonneg(op.warmup_median_ns);
}

void fill_cold_warm(OpTiming & op) {
    fill_warmup_summary(op);
    if (op.measured_samples_ns.empty()) {
        return;
    }
    const double first = op.measured_samples_ns.front();
    op.first_measured_ns = first;
    if (op.stats.defined() && op.stats.median_ns > 0.0 &&
        finite_nonneg(first)) {
        op.cold_warm_ratio = first / op.stats.median_ns;
        op.cache_effect_ns = first - op.stats.median_ns;
    }
}

void fill_throughput(OpTiming & op, size_t input_bytes) {
    op.throughput_defined = false;
    op.ops_per_sec = 0.0;
    op.bytes_per_sec = 0.0;
    if (!op.stats.defined() || op.stats.median_ns <= 0.0) {
        return;
    }
    const double ops = 1e9 / op.stats.median_ns;
    const double bytes = static_cast<double>(input_bytes) * 1e9 /
                         op.stats.median_ns;
    if (!std::isfinite(ops) || !std::isfinite(bytes) || ops < 0.0 ||
        bytes < 0.0) {
        return;
    }
    op.ops_per_sec = ops;
    op.bytes_per_sec = bytes;
    op.throughput_defined = true;
}

void finalize_op_timing(OpTiming & op, size_t input_bytes,
                        const StatsConfig & stats_cfg) {
    op.stats = analyze_samples(op.measured_samples_ns, stats_cfg);
    op.outliers = detect_outliers(op.measured_samples_ns, stats_cfg);
    op.warmup_count = op.warmup_samples_ns.size();
    op.measured_count = op.measured_samples_ns.size();
    fill_cold_warm(op);
    fill_throughput(op, input_bytes);
    if (op.stats.status == Status::Ok) {
        op.status = Status::Ok;
        op.status_token = "OBSERVED";
    } else {
        op.status = op.stats.status;
        op.status_token = op.stats.status_token;
    }
    if (op.throughput_defined == false && op.stats.status == Status::Ok &&
        op.stats.median_ns > 0.0) {
        // Throughput overflow guard.
        op.status = Status::Rejected;
        op.status_token = "RED:nonfinite-time";
    }
}

// =============================================================================
// Canonical JSON fragments
// =============================================================================

std::string stats_json(const RobustStats & st) {
    std::string out;
    ObjWriter w(out);
    w.str("status", status_name(st.status));
    w.str("status_token", st.status_token);
    w.u64("count", st.count);
    w.dbl("min_ns", st.min_ns);
    w.dbl("max_ns", st.max_ns);
    w.dbl("mean_ns", st.mean_ns);
    w.dbl("median_ns", st.median_ns);
    w.dbl("p90_ns", st.p90_ns);
    w.dbl("p95_ns", st.p95_ns);
    w.dbl("mad_ns", st.mad_ns);
    w.dbl("scaled_mad_ns", st.scaled_mad_ns);
    w.dbl("bootstrap_lower_ns", st.bootstrap_lower_ns);
    w.dbl("bootstrap_upper_ns", st.bootstrap_upper_ns);
    w.boolean("bootstrap_defined", st.bootstrap_defined);
    w.u64("bootstrap_resamples", st.bootstrap_resamples);
    w.u64("bootstrap_seed", st.bootstrap_seed);
    w.close();
    return out;
}

std::string outliers_json(const OutlierReport & o) {
    std::string out;
    ObjWriter w(out);
    w.boolean("defined", o.defined);
    w.str("status_token", o.status_token);
    w.u64("count", o.count);
    w.raw("indices",
          json_array(
              [&](std::string & s, size_t i) {
                  s += std::to_string(o.indices[i]);
              },
              o.indices.size()));
    w.raw("mask",
          json_array(
              [&](std::string & s, size_t i) {
                  s += o.mask[i] ? "true" : "false";
              },
              o.mask.size()));
    w.dbl("median_ns", o.median_ns);
    w.dbl("scaled_mad_ns", o.scaled_mad_ns);
    w.dbl("threshold_ns", o.threshold_ns);
    w.close();
    return out;
}

std::string op_timing_json(const OpTiming & op) {
    std::string out;
    ObjWriter w(out);
    w.str("status", status_name(op.status));
    w.str("status_token", op.status_token);
    w.raw("stats", stats_json(op.stats));
    w.raw("outliers", outliers_json(op.outliers));
    w.raw("warmup_samples_ns", json_double_array(op.warmup_samples_ns));
    w.raw("measured_samples_ns", json_double_array(op.measured_samples_ns));
    w.u64("warmup_count", op.warmup_count);
    w.u64("measured_count", op.measured_count);
    w.u64("failed_calls", op.failed_calls);
    w.u64("timed_out_calls", op.timed_out_calls);
    w.dbl("ops_per_sec", op.ops_per_sec);
    w.dbl("bytes_per_sec", op.bytes_per_sec);
    w.boolean("throughput_defined", op.throughput_defined);
    w.u64("memory_bytes_touched", op.memory_bytes_touched);
    w.dbl("memory_ratio", op.memory_ratio);
    w.boolean("memory_defined", op.memory_defined);
    w.dbl("warmup_first_ns", op.warmup_first_ns);
    w.dbl("warmup_median_ns", op.warmup_median_ns);
    w.boolean("warmup_defined", op.warmup_defined);
    w.dbl("first_measured_ns", op.first_measured_ns);
    w.dbl("cold_warm_ratio", op.cold_warm_ratio);
    w.dbl("cache_effect_ns", op.cache_effect_ns);
    w.close();
    return out;
}

std::string codec_result_json(const CodecResult & c) {
    std::string out;
    ObjWriter w(out);
    w.str("id", c.id);
    w.str("status", status_name(c.status));
    w.str("status_token", c.status_token);
    w.u64("rank", c.rank);
    w.u64("input_bytes", c.input_bytes);
    w.u64("encoded_bytes", c.encoded_bytes);
    w.dbl("compression_ratio", c.compression_ratio);
    w.boolean("compression_defined", c.compression_defined);
    w.boolean("roundtrip_checked", c.roundtrip_checked);
    w.boolean("roundtrip_exact", c.roundtrip_exact);
    w.dbl("total_median_ns", c.total_median_ns);
    w.raw("encode", op_timing_json(c.encode));
    w.raw("decode", op_timing_json(c.decode));
    w.close();
    return out;
}

std::string wilcoxon_json(const WilcoxonResult & wres) {
    std::string out;
    ObjWriter w(out);
    w.boolean("defined", wres.defined);
    w.str("status_token", wres.status_token);
    w.u64("n_pairs", wres.n_pairs);
    w.u64("n_nonzero", wres.n_nonzero);
    w.dbl("w_plus", wres.w_plus);
    w.dbl("w_minus", wres.w_minus);
    w.dbl("z", wres.z);
    w.dbl("p_value", wres.p_value);
    w.boolean("exact", wres.exact);
    w.boolean("significant", wres.significant);
    w.close();
    return out;
}

std::string ratio_comparison_json(const RatioComparison & r) {
    std::string out;
    ObjWriter w(out);
    w.boolean("defined", r.defined);
    w.str("status_token", r.status_token);
    w.dbl("baseline_median_ns", r.baseline_median_ns);
    w.dbl("candidate_median_ns", r.candidate_median_ns);
    w.dbl("ratio", r.ratio);
    w.dbl("speedup", r.speedup);
    w.dbl("ratio_ci_lower", r.ratio_ci_lower);
    w.dbl("ratio_ci_upper", r.ratio_ci_upper);
    w.boolean("ratio_ci_defined", r.ratio_ci_defined);
    w.dbl("delta_median_ns", r.delta_median_ns);
    w.raw("wilcoxon", wilcoxon_json(r.wilcoxon));
    w.boolean("regression", r.regression);
    w.boolean("improvement", r.improvement);
    w.str("verdict", r.verdict);
    w.close();
    return out;
}

std::string codec_comparison_json(const CodecComparison & c) {
    std::string out;
    ObjWriter w(out);
    w.str("baseline_id", c.baseline_id);
    w.str("candidate_id", c.candidate_id);
    w.raw("encode", ratio_comparison_json(c.encode));
    w.raw("decode", ratio_comparison_json(c.decode));
    w.raw("total", ratio_comparison_json(c.total));
    w.boolean("regression", c.regression);
    w.str("verdict", c.verdict);
    w.close();
    return out;
}

} // namespace

// =============================================================================
// Public deterministic helpers
// =============================================================================

std::string sha256_hex(const void * data, size_t len) {
    Sha256 h;
    h.update(static_cast<const uint8_t *>(data), len);
    return h.hex();
}

std::string sha256_hex(const std::string & bytes) {
    return sha256_hex(bytes.data(), bytes.size());
}

bool is_sha256_hex(const std::string & s) noexcept {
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

Rng::Rng(uint64_t seed) noexcept : state(seed) {}

uint64_t Rng::next() noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double Rng::unit() noexcept {
    // 53-bit precision in [0,1).
    return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
}

uint64_t Rng::bounded(uint64_t bound) noexcept {
    if (bound == 0u) {
        return 0u;
    }
    return next() % bound;
}

Fixture make_fixture(const FixtureSpec & spec) {
    Fixture fx;
    fx.seed = spec.seed;
    fx.size = spec.size;
    fx.pattern = spec.pattern;
    if (spec.size == 0u || spec.size > kMaxFixtureBytes || spec.pattern > 3u) {
        fx.sha256 = "NODATA:invalid-fixture-spec";
        return fx;
    }
    fx.bytes.resize(spec.size);
    if (spec.pattern == 0u) {
        Rng rng(spec.seed);
        for (size_t i = 0; i < spec.size; ++i) {
            fx.bytes[i] = static_cast<uint8_t>(rng.next() & 0xffu);
        }
    } else if (spec.pattern == 1u) {
        for (size_t i = 0; i < spec.size; ++i) {
            fx.bytes[i] = static_cast<uint8_t>(
                (static_cast<uint64_t>(i) * 37u + spec.seed) & 0xffu);
        }
    } else if (spec.pattern == 2u) {
        std::fill(fx.bytes.begin(), fx.bytes.end(), static_cast<uint8_t>(0xa5u));
    } else {
        for (size_t i = 0; i < spec.size; ++i) {
            const uint64_t v = static_cast<uint64_t>(i) + spec.seed;
            fx.bytes[i] = ((v % 16u) == 0u) ? 0xffu : 0x00u;
        }
    }
    fx.sha256 = sha256_hex(
        reinterpret_cast<const char *>(fx.bytes.data()), fx.bytes.size());
    return fx;
}

bool valid_stats_config(const StatsConfig & cfg) noexcept {
    if (cfg.min_samples == 0u) {
        return false;
    }
    if (cfg.bootstrap_resamples > kMaxBootstrapResamples) {
        return false;
    }
    if (!valid_confidence(cfg.bootstrap_confidence)) {
        return false;
    }
    if (!std::isfinite(cfg.outlier_mad_k) || cfg.outlier_mad_k <= 0.0) {
        return false;
    }
    return true;
}

bool valid_comparison_config(const ComparisonConfig & cfg) noexcept {
    if (!valid_stats_config(cfg.stats)) {
        return false;
    }
    if (cfg.bootstrap_resamples > kMaxBootstrapResamples) {
        return false;
    }
    if (!std::isfinite(cfg.alpha) || cfg.alpha <= 0.0 || cfg.alpha >= 1.0) {
        return false;
    }
    if (!std::isfinite(cfg.regression_ratio_threshold) ||
        cfg.regression_ratio_threshold <= 0.0) {
        return false;
    }
    if (!std::isfinite(cfg.improvement_ratio_threshold) ||
        cfg.improvement_ratio_threshold <= 0.0) {
        return false;
    }
    return true;
}

RobustStats analyze_samples(const std::vector<double> & samples_ns,
                            const StatsConfig & cfg) {
    RobustStats st;
    st.bootstrap_seed = cfg.bootstrap_seed;
    st.bootstrap_resamples = cfg.bootstrap_resamples;
    st.count = samples_ns.size();
    if (!valid_stats_config(cfg)) {
        st.status = Status::Rejected;
        st.status_token = "RED:invalid-config";
        return st;
    }
    if (samples_ns.size() < static_cast<size_t>(cfg.min_samples)) {
        st.status = Status::NoData;
        st.status_token = "NODATA:insufficient-samples";
        return st;
    }
    for (double v : samples_ns) {
        if (!std::isfinite(v)) {
            st.status = Status::Rejected;
            st.status_token = "RED:nonfinite-sample";
            return st;
        }
        if (v < 0.0) {
            st.status = Status::Rejected;
            st.status_token = "RED:negative-sample";
            return st;
        }
    }
    std::vector<double> sorted = samples_ns;
    std::sort(sorted.begin(), sorted.end());
    st.min_ns = sorted.front();
    st.max_ns = sorted.back();
    double sum = 0.0;
    for (double v : sorted) {
        sum += v;
    }
    st.mean_ns = sum / static_cast<double>(sorted.size());
    st.median_ns = median_sorted(sorted);
    st.p90_ns = percentile_sorted(sorted, 0.90);
    st.p95_ns = percentile_sorted(sorted, 0.95);
    std::vector<double> dev;
    dev.reserve(sorted.size());
    for (double v : sorted) {
        dev.push_back(std::fabs(v - st.median_ns));
    }
    std::sort(dev.begin(), dev.end());
    st.mad_ns = median_sorted(dev);
    st.scaled_mad_ns = 1.4826 * st.mad_ns;

    if (!finite_nonneg(st.median_ns) || st.median_ns <= 0.0) {
        st.status = Status::NoData;
        st.status_token = "NODATA:zero-time";
        return st;
    }

    if (cfg.bootstrap_resamples > 0u) {
        Rng rng(cfg.bootstrap_seed);
        std::vector<double> medians;
        medians.reserve(cfg.bootstrap_resamples);
        const uint64_t n = sorted.size();
        std::vector<double> resample(sorted.size());
        for (uint32_t r = 0; r < cfg.bootstrap_resamples; ++r) {
            for (uint64_t i = 0; i < n; ++i) {
                resample[i] = samples_ns[static_cast<size_t>(rng.bounded(n))];
            }
            std::sort(resample.begin(), resample.end());
            medians.push_back(median_sorted(resample));
        }
        std::sort(medians.begin(), medians.end());
        const double tail = (1.0 - cfg.bootstrap_confidence) * 0.5;
        st.bootstrap_lower_ns = percentile_sorted(medians, tail);
        st.bootstrap_upper_ns = percentile_sorted(medians, 1.0 - tail);
        st.bootstrap_defined = finite_nonneg(st.bootstrap_lower_ns) &&
                               finite_nonneg(st.bootstrap_upper_ns) &&
                               st.bootstrap_lower_ns <= st.bootstrap_upper_ns;
    }

    st.status = Status::Ok;
    st.status_token = "OBSERVED";
    // Final nonfinite guard on all derived statistics.
    if (!std::isfinite(st.mean_ns) || !std::isfinite(st.mad_ns) ||
        !std::isfinite(st.scaled_mad_ns) || !std::isfinite(st.p90_ns) ||
        !std::isfinite(st.p95_ns) ||
        (st.bootstrap_defined &&
         (!std::isfinite(st.bootstrap_lower_ns) ||
          !std::isfinite(st.bootstrap_upper_ns)))) {
        st.status = Status::Rejected;
        st.status_token = "RED:nonfinite-statistic";
    }
    return st;
}

OutlierReport detect_outliers(const std::vector<double> & samples_ns,
                              const StatsConfig & cfg) {
    OutlierReport rep;
    const RobustStats st = analyze_samples(samples_ns, cfg);
    if (!st.defined()) {
        rep.defined = false;
        rep.status_token = st.status_token;
        return rep;
    }
    rep.median_ns = st.median_ns;
    rep.scaled_mad_ns = st.scaled_mad_ns;
    rep.threshold_ns = st.median_ns + cfg.outlier_mad_k * st.scaled_mad_ns;
    rep.mask.assign(samples_ns.size(), false);
    for (size_t i = 0; i < samples_ns.size(); ++i) {
        bool is_outlier = false;
        if (st.scaled_mad_ns > 0.0) {
            is_outlier =
                std::fabs(samples_ns[i] - st.median_ns) >
                cfg.outlier_mad_k * st.scaled_mad_ns;
        } else {
            is_outlier = samples_ns[i] != st.median_ns;
        }
        if (is_outlier) {
            rep.mask[i] = true;
            rep.indices.push_back(static_cast<uint64_t>(i));
        }
    }
    rep.count = rep.indices.size();
    rep.defined = true;
    rep.status_token = "OBSERVED";
    return rep;
}

WilcoxonResult wilcoxon_signed_rank(const std::vector<double> & baseline_ns,
                                    const std::vector<double> & candidate_ns,
                                    double alpha) {
    WilcoxonResult res;
    if (!std::isfinite(alpha) || alpha <= 0.0 || alpha >= 1.0) {
        res.status_token = "RED:invalid-config";
        return res;
    }
    if (baseline_ns.size() != candidate_ns.size()) {
        res.status_token = "RED:unpaired-size-mismatch";
        return res;
    }
    res.n_pairs = baseline_ns.size();
    if (res.n_pairs == 0u) {
        res.status_token = "NODATA:insufficient-samples";
        return res;
    }
    for (size_t i = 0; i < baseline_ns.size(); ++i) {
        if (!std::isfinite(baseline_ns[i]) || !std::isfinite(candidate_ns[i])) {
            res.status_token = "RED:nonfinite-sample";
            return res;
        }
        if (baseline_ns[i] < 0.0 || candidate_ns[i] < 0.0) {
            res.status_token = "RED:negative-sample";
            return res;
        }
    }
    struct Diff {
        double abs_d;
        int sign;
    };
    std::vector<Diff> diffs;
    diffs.reserve(baseline_ns.size());
    for (size_t i = 0; i < baseline_ns.size(); ++i) {
        const double d = candidate_ns[i] - baseline_ns[i];
        if (d > 0.0) {
            diffs.push_back({d, 1});
        } else if (d < 0.0) {
            diffs.push_back({-d, -1});
        }
    }
    if (diffs.empty()) {
        res.status_token = "NODATA:zero-differences";
        return res;
    }
    std::sort(diffs.begin(), diffs.end(), [](const Diff & a, const Diff & b) {
        if (a.abs_d != b.abs_d) {
            return a.abs_d < b.abs_d;
        }
        return a.sign < b.sign;
    });
    const size_t n = diffs.size();
    res.n_nonzero = static_cast<uint64_t>(n);
    std::vector<double> ranks(n, 0.0);
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && diffs[j].abs_d == diffs[i].abs_d) {
            ++j;
        }
        const double avg_rank =
            (static_cast<double>(i + 1) + static_cast<double>(j)) * 0.5;
        for (size_t k = i; k < j; ++k) {
            ranks[k] = avg_rank;
        }
        i = j;
    }
    double w_plus = 0.0;
    double w_minus = 0.0;
    double rank_sq_sum = 0.0;
    for (size_t k = 0; k < n; ++k) {
        if (diffs[k].sign > 0) {
            w_plus += ranks[k];
        } else {
            w_minus += ranks[k];
        }
        rank_sq_sum += ranks[k] * ranks[k];
    }
    res.w_plus = w_plus;
    res.w_minus = w_minus;
    const double mean = 0.25 * static_cast<double>(n) *
                        static_cast<double>(n + 1u);
    const double variance = 0.25 * rank_sq_sum;
    if (variance > 0.0) {
        const double z_abs =
            std::max(0.0, std::fabs(w_plus - mean) - 0.5) / std::sqrt(variance);
        res.z = z_abs;
    }
    if (n <= 16u) {
        res.exact = true;
        std::vector<uint32_t> weights(n, 0u);
        uint32_t max_sum = 0u;
        for (size_t k = 0; k < n; ++k) {
            const uint32_t w2 = static_cast<uint32_t>(
                std::llround(ranks[k] * 2.0));
            weights[k] = w2;
            max_sum += w2;
        }
        std::vector<uint64_t> dp(static_cast<size_t>(max_sum) + 1u, 0u);
        dp[0] = 1u;
        uint32_t cur = 0u;
        for (uint32_t w : weights) {
            for (uint32_t s = cur + 1u; s-- > 0u;) {
                if (dp[s] != 0u) {
                    dp[s + w] += dp[s];
                }
            }
            cur += w;
        }
        const uint32_t w2_obs = static_cast<uint32_t>(
            std::llround(w_plus * 2.0));
        uint64_t low = 0u;
        uint64_t high = 0u;
        for (uint32_t s = 0u; s <= max_sum; ++s) {
            if (s <= w2_obs) {
                low += dp[s];
            }
            if (s >= w2_obs) {
                high += dp[s];
            }
        }
        const uint64_t total = (1ULL << n);
        const uint64_t tail = std::min(low, high);
        double p = (2.0 * static_cast<double>(tail)) /
                   static_cast<double>(total);
        if (p > 1.0) {
            p = 1.0;
        }
        if (!std::isfinite(p) || p < 0.0) {
            p = 1.0;
        }
        res.p_value = p;
    } else {
        res.exact = false;
        if (variance > 0.0) {
            res.p_value = std::erfc(res.z / std::sqrt(2.0));
        } else {
            res.p_value = 1.0;
        }
        if (!std::isfinite(res.p_value) || res.p_value < 0.0) {
            res.p_value = 1.0;
        }
        if (res.p_value > 1.0) {
            res.p_value = 1.0;
        }
    }
    res.significant = res.p_value < alpha;
    res.defined = true;
    res.status_token = "OBSERVED";
    return res;
}

RatioComparison compare_paired(const std::vector<double> & baseline_ns,
                               const std::vector<double> & candidate_ns,
                               const ComparisonConfig & cfg) {
    RatioComparison out;
    if (!valid_comparison_config(cfg)) {
        out.status_token = "RED:invalid-config";
        out.verdict = out.status_token;
        return out;
    }
    if (baseline_ns.size() != candidate_ns.size()) {
        out.status_token = "RED:unpaired-size-mismatch";
        out.verdict = out.status_token;
        return out;
    }
    const RobustStats base = analyze_samples(baseline_ns, cfg.stats);
    if (!base.defined()) {
        out.status_token = base.status_token;
        out.verdict = out.status_token;
        return out;
    }
    const RobustStats cand = analyze_samples(candidate_ns, cfg.stats);
    if (!cand.defined()) {
        out.status_token = cand.status_token;
        out.verdict = out.status_token;
        return out;
    }
    out.baseline_median_ns = base.median_ns;
    out.candidate_median_ns = cand.median_ns;
    out.ratio = cand.median_ns / base.median_ns;
    out.speedup = base.median_ns / cand.median_ns;
    out.delta_median_ns = cand.median_ns - base.median_ns;
    if (!std::isfinite(out.ratio) || !std::isfinite(out.speedup) ||
        !std::isfinite(out.delta_median_ns) || out.ratio <= 0.0 ||
        out.speedup <= 0.0) {
        out.status_token = "RED:nonfinite-ratio";
        out.verdict = out.status_token;
        return out;
    }
    out.wilcoxon = wilcoxon_signed_rank(baseline_ns, candidate_ns, cfg.alpha);

    if (cfg.bootstrap_resamples > 0u) {
        Rng rng(cfg.bootstrap_seed);
        const size_t n = baseline_ns.size();
        std::vector<double> ratios;
        ratios.reserve(cfg.bootstrap_resamples);
        std::vector<double> rb(n);
        std::vector<double> rc(n);
        for (uint32_t r = 0; r < cfg.bootstrap_resamples; ++r) {
            for (size_t i = 0; i < n; ++i) {
                const size_t idx =
                    static_cast<size_t>(rng.bounded(static_cast<uint64_t>(n)));
                rb[i] = baseline_ns[idx];
                rc[i] = candidate_ns[idx];
            }
            std::sort(rb.begin(), rb.end());
            std::sort(rc.begin(), rc.end());
            const double bm = median_sorted(rb);
            const double cm = median_sorted(rc);
            if (bm > 0.0 && cm > 0.0 && std::isfinite(bm) &&
                std::isfinite(cm)) {
                ratios.push_back(cm / bm);
            }
        }
        if (!ratios.empty()) {
            std::sort(ratios.begin(), ratios.end());
            const double tail =
                (1.0 - cfg.stats.bootstrap_confidence) * 0.5;
            out.ratio_ci_lower = percentile_sorted(ratios, tail);
            out.ratio_ci_upper = percentile_sorted(ratios, 1.0 - tail);
            out.ratio_ci_defined =
                std::isfinite(out.ratio_ci_lower) &&
                std::isfinite(out.ratio_ci_upper) &&
                out.ratio_ci_lower <= out.ratio_ci_upper;
        }
    }

    const bool significant =
        out.wilcoxon.defined && out.wilcoxon.p_value < cfg.alpha;
    out.regression = out.ratio > cfg.regression_ratio_threshold &&
                     (!out.wilcoxon.defined || significant);
    out.improvement = out.ratio < cfg.improvement_ratio_threshold &&
                      (!out.wilcoxon.defined || significant);
    out.defined = true;
    out.status_token = "OBSERVED";
    if (out.regression) {
        out.verdict = "REGRESSION";
    } else if (out.improvement) {
        out.verdict = "IMPROVEMENT";
    } else {
        out.verdict = "SIMILAR";
    }
    return out;
}

std::vector<ScheduleEntry> build_schedule(size_t codec_count, uint32_t rounds,
                                          uint32_t measured_iterations,
                                          uint64_t order_seed) {
    std::vector<ScheduleEntry> out;
    if (codec_count == 0u || codec_count > kMaxCodecs || rounds == 0u ||
        rounds > kMaxRounds || measured_iterations == 0u ||
        measured_iterations > kMaxIterations) {
        return out;
    }
    out.reserve(codec_count * std::min(rounds, measured_iterations));
    for (uint32_t r = 0; r < rounds; ++r) {
        const uint32_t base = measured_iterations / rounds;
        const uint32_t rem = measured_iterations % rounds;
        const uint32_t count = base + (r < rem ? 1u : 0u);
        if (count == 0u) {
            continue;
        }
        Rng rng(order_seed ^
                (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(r + 1u)));
        std::vector<uint32_t> perm(codec_count);
        std::iota(perm.begin(), perm.end(), 0u);
        for (size_t i = codec_count - 1u; i > 0u; --i) {
            const size_t j =
                static_cast<size_t>(rng.bounded(static_cast<uint64_t>(i + 1u)));
            std::swap(perm[i], perm[j]);
        }
        for (uint32_t idx : perm) {
            out.push_back(ScheduleEntry{r, idx, count});
        }
    }
    return out;
}

std::string schedule_sha256(const std::vector<ScheduleEntry> & schedule) {
    std::string text = "kvtiming-schedule-v1\n";
    for (const ScheduleEntry & e : schedule) {
        text += std::to_string(e.round);
        text.push_back(',');
        text += std::to_string(e.codec_index);
        text.push_back(',');
        text += std::to_string(e.iterations);
        text.push_back('\n');
    }
    return sha256_hex(text);
}

// =============================================================================
// Wildcard-free affinity observation (best effort)
// =============================================================================

std::string cpu_affinity_note() {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        std::string s = "affinity-cpus=";
        bool any = false;
        bool first = true;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) {
                any = true;
                if (!first) {
                    s.push_back(',');
                }
                s += std::to_string(cpu);
                first = false;
                if (s.size() >= 160u) {
                    s += ",...";
                    break;
                }
            }
        }
        if (any) {
            return s;
        }
        return "NODATA:affinity-empty";
    }
    return "NODATA:affinity-unavailable";
#else
    return "NODATA:affinity-unavailable";
#endif
}

namespace {

bool try_pin_cpu(int32_t cpu, std::string & note) {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) {
        note = "pin-failed:invalid-cpu";
        return false;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) == 0) {
        note = "pinned-cpu=" + std::to_string(cpu);
        return true;
    }
    note = "pin-failed:sched_setaffinity";
    return false;
#else
    (void)cpu;
    note = "pin-unavailable";
    return false;
#endif
}

// =============================================================================
// Receipt canonicalization
// =============================================================================

std::string codecs_json(const std::vector<CodecResult> & codecs) {
    return json_array(
        [&](std::string & out, size_t i) {
            out += codec_result_json(codecs[i]);
        },
        codecs.size());
}

std::string comparisons_json(const std::vector<CodecComparison> & comparisons) {
    return json_array(
        [&](std::string & out, size_t i) {
            out += codec_comparison_json(comparisons[i]);
        },
        comparisons.size());
}

} // namespace

std::string canonical_json(const RunReceipt & receipt) {
    std::string out;
    ObjWriter w(out);
    w.u64("schema_version", receipt.schema_version);
    w.str("protocol_id", receipt.protocol_id);
    w.str("execution_class", receipt.execution_class);
    w.str("scope_note", receipt.scope_note);
    w.str("fixture_label", receipt.fixture_label);
    w.str("status", status_name(receipt.status));
    w.str("status_token", receipt.status_token);
    w.str("fixture_sha256", receipt.fixture_sha256);
    w.u64("fixture_bytes", receipt.fixture_bytes);
    w.u64("order_seed", receipt.order_seed);
    w.u64("fixture_seed", receipt.fixture_seed);
    w.u64("bootstrap_seed", receipt.bootstrap_seed);
    w.u64("warmup_iterations", receipt.warmup_iterations);
    w.u64("measured_iterations", receipt.measured_iterations);
    w.u64("rounds", receipt.rounds);
    w.u64("bootstrap_resamples", receipt.bootstrap_resamples);
    w.u64("comparison_bootstrap_seed", receipt.comparison_bootstrap_seed);
    w.u64("comparison_bootstrap_resamples",
          receipt.comparison_bootstrap_resamples);
    w.dbl("alpha", receipt.alpha);
    w.dbl("regression_ratio_threshold",
          receipt.regression_ratio_threshold);
    w.dbl("improvement_ratio_threshold",
          receipt.improvement_ratio_threshold);
    w.u64("budget_ns", receipt.budget_ns);
    w.u64("per_op_timeout_ns", receipt.per_op_timeout_ns);
    w.str("schedule_sha256", receipt.schedule_sha256);
    w.str("baseline_id", receipt.baseline_id);
    w.boolean("cpu_pinned", receipt.cpu_pinned);
    w.i64("cpu_index", receipt.cpu_index);
    w.str("cpu_affinity", receipt.cpu_affinity);
    w.str("environment_note", receipt.environment_note);
    w.str("noise_note", receipt.noise_note);
    w.raw("notes", json_string_array(receipt.notes));
    w.raw("codecs", codecs_json(receipt.codecs));
    w.raw("comparisons", comparisons_json(receipt.comparisons));
    w.close();
    return out;
}

std::string compute_receipt_sha256(const RunReceipt & receipt) {
    return sha256_hex(receipt.canonical_json);
}

void seal_receipt(RunReceipt & receipt) {
    receipt.canonical_json = canonical_json(receipt);
    receipt.receipt_sha256 = sha256_hex(receipt.canonical_json);
}

Verification verify_receipt(const RunReceipt & receipt) {
    Verification v;
    if (receipt.canonical_json.empty()) {
        v.ok = false;
        v.status_token = "RED:receipt-missing";
        v.reason = "canonical_json is empty";
        return v;
    }
    if (!is_sha256_hex(receipt.receipt_sha256)) {
        v.ok = false;
        v.status_token = "RED:receipt-digest-invalid";
        v.reason = "receipt_sha256 is not 64 lowercase hex characters";
        return v;
    }
    const std::string expected = canonical_json(receipt);
    if (expected != receipt.canonical_json) {
        v.ok = false;
        v.status_token = "RED:receipt-tamper";
        v.reason = "receipt fields do not match canonical_json";
        return v;
    }
    if (sha256_hex(receipt.canonical_json) != receipt.receipt_sha256) {
        v.ok = false;
        v.status_token = "RED:receipt-digest-mismatch";
        v.reason = "receipt_sha256 does not match canonical_json";
        return v;
    }
    if (!(starts_with(receipt.status_token, "OBSERVED") ||
          starts_with(receipt.status_token, "NODATA:") ||
          starts_with(receipt.status_token, "RED:"))) {
        v.ok = false;
        v.status_token = "RED:receipt-status-invalid";
        v.reason = "status_token lacks typed prefix";
        return v;
    }
    v.ok = true;
    v.status_token = "OBSERVED";
    v.reason = "canonical json and sha256 verified";
    return v;
}

// =============================================================================
// Benchmark driver internals
// =============================================================================

namespace {

RunReceipt base_receipt(const TimingConfig & config, const Fixture * fixture) {
    RunReceipt r;
    r.protocol_id = config.protocol_id;
    r.execution_class = execution_class();
    r.scope_note = scope_note();
    r.fixture_label = fixture_label();
    r.fixture_bytes = fixture != nullptr ? fixture->size : config.fixture_bytes;
    r.fixture_sha256 =
        fixture != nullptr ? fixture->sha256 : "NODATA:fixture-not-built";
    r.order_seed = config.order_seed;
    r.fixture_seed = config.fixture_seed;
    r.bootstrap_seed = config.stats.bootstrap_seed;
    r.warmup_iterations = config.warmup_iterations;
    r.measured_iterations = config.measured_iterations;
    r.rounds = config.rounds;
    r.bootstrap_resamples = config.stats.bootstrap_resamples;
    r.comparison_bootstrap_seed = config.compare.bootstrap_seed;
    r.comparison_bootstrap_resamples = config.compare.bootstrap_resamples;
    r.alpha = config.compare.alpha;
    r.regression_ratio_threshold = config.compare.regression_ratio_threshold;
    r.improvement_ratio_threshold =
        config.compare.improvement_ratio_threshold;
    r.budget_ns = config.budget_ns;
    r.per_op_timeout_ns = config.per_op_timeout_ns;
    r.cpu_index = config.cpu_index;
    r.cpu_pinned = false;
    r.cpu_affinity = cpu_affinity_note();
    const unsigned hc = std::thread::hardware_concurrency();
    r.environment_note =
        "steady_clock monotonic; hardware_concurrency=" +
        std::to_string(hc) +
        "; affinity observed via sched_getaffinity (best-effort); pin_cpu=" +
        std::string(config.pin_cpu ? "requested" : "off");
    r.noise_note =
        "CPU frequency scaling, SMT, co-tenants and OS scheduling are "
        "uncontrolled noise; seeded round interleaving, warmup, paired "
        "bootstrap and Wilcoxon signed-rank mitigate drift; no quantum claim";
    r.notes.push_back(
        "SYNTHETIC: deterministic PRNG fixture; results describe caller "
        "callbacks only, not model quality or production throughput");
    r.notes.push_back(std::string("CLASSICAL_CPU: ") + classical_note());
    r.notes.push_back(
        "NOISE_NOTE: " + r.noise_note);
    return r;
}

bool config_valid(const TimingConfig & c, std::string & why) {
    if (c.measured_iterations == 0u || c.measured_iterations > kMaxIterations) {
        why = "measured_iterations out of range";
        return false;
    }
    if (c.warmup_iterations > kMaxIterations) {
        why = "warmup_iterations out of range";
        return false;
    }
    if (c.rounds == 0u || c.rounds > kMaxRounds) {
        why = "rounds out of range";
        return false;
    }
    if (c.fixture_bytes == 0u || c.fixture_bytes > kMaxFixtureBytes) {
        why = "fixture_bytes out of range";
        return false;
    }
    if (c.fixture_pattern > 3u) {
        why = "fixture_pattern out of range";
        return false;
    }
    if (!valid_stats_config(c.stats)) {
        why = "invalid stats config";
        return false;
    }
    if (!valid_comparison_config(c.compare)) {
        why = "invalid comparison config";
        return false;
    }
    if (c.compare.stats.bootstrap_resamples > kMaxBootstrapResamples) {
        why = "comparison bootstrap_resamples out of range";
        return false;
    }
    return true;
}

enum class CallOutcome {
    Ok,
    Failed,
    TimedOut,
    BudgetExceeded,
    NonFinite,
};

const uint8_t kDummyByte = 0u;

CallOutcome timed_call(const CodecOp & op, const std::vector<uint8_t> & input,
                       size_t input_size, std::vector<uint8_t> & out,
                       std::chrono::steady_clock::time_point budget_start,
                       const TimingConfig & config, double & elapsed_ns,
                       OpResult & op_result) {
    elapsed_ns = 0.0;
    op_result = OpResult{};
    using clock = std::chrono::steady_clock;
    if (config.budget_ns > 0u) {
        const auto now = clock::now();
        const double used =
            std::chrono::duration<double, std::nano>(now - budget_start).count();
        if (std::isfinite(used) && used >= static_cast<double>(config.budget_ns)) {
            return CallOutcome::BudgetExceeded;
        }
    }
    const uint8_t * ptr = input_size == 0u
                              ? &kDummyByte
                              : (input.empty() ? &kDummyByte : input.data());
    const auto t0 = clock::now();
    out.clear();
    op_result = op(ptr, input_size, out);
    const auto t1 = clock::now();
    elapsed_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    if (!std::isfinite(elapsed_ns) || elapsed_ns < 0.0) {
        return CallOutcome::NonFinite;
    }
    if (!op_result.ok) {
        return CallOutcome::Failed;
    }
    if (config.per_op_timeout_ns > 0u &&
        elapsed_ns > static_cast<double>(config.per_op_timeout_ns)) {
        return CallOutcome::TimedOut;
    }
    if (config.budget_ns > 0u) {
        const double used =
            std::chrono::duration<double, std::nano>(t1 - budget_start).count();
        if (std::isfinite(used) &&
            used >= static_cast<double>(config.budget_ns)) {
            return CallOutcome::BudgetExceeded;
        }
    }
    return CallOutcome::Ok;
}

void account_memory(OpTiming & op, const OpResult & res, uint64_t declared,
                    size_t input_bytes) {
    const uint64_t touched = res.memory_bytes > 0u ? res.memory_bytes : declared;
    if (touched > op.memory_bytes_touched) {
        op.memory_bytes_touched = touched;
    }
    if (op.memory_bytes_touched > 0u && input_bytes > 0u) {
        op.memory_defined = true;
        op.memory_ratio = static_cast<double>(op.memory_bytes_touched) /
                          static_cast<double>(input_bytes);
    }
}

struct CodecState {
    CodecResult result;
    bool stopped = false;
    bool stop_rejected = false;
    std::string stop_token;
    int stop_op = -1; // 0 encode, 1 decode
    std::vector<uint8_t> encoded;
    std::vector<uint8_t> decoded;
    bool have_encoded = false;
    bool have_decoded = false;
    bool roundtrip_done = false;
};

void note_stop(CodecState & st, int op_index, CallOutcome outcome,
               const std::string & op_error) {
    st.stopped = true;
    st.stop_op = op_index;
    OpTiming & op = op_index == 0 ? st.result.encode : st.result.decode;
    switch (outcome) {
    case CallOutcome::Ok:
        break;
    case CallOutcome::Failed: {
        ++op.failed_calls;
        st.stop_rejected = true;
        const std::string base = op_index == 0 ? "RED:encode-failed"
                                               : "RED:decode-failed";
        st.stop_token = op_error.empty() ? base : base + ":" + op_error;
        break;
    }
    case CallOutcome::TimedOut:
        ++op.timed_out_calls;
        st.stop_rejected = false;
        st.stop_token = "NODATA:op-timeout";
        break;
    case CallOutcome::BudgetExceeded:
        st.stop_rejected = false;
        st.stop_token = "NODATA:budget-exceeded";
        break;
    case CallOutcome::NonFinite:
        st.stop_rejected = true;
        st.stop_token = "RED:nonfinite-time";
        break;
    }
}

void check_roundtrip(CodecState & st, const Fixture & fixture) {
    if (st.roundtrip_done || !st.have_encoded) {
        return;
    }
    st.roundtrip_done = true;
    st.result.roundtrip_checked = true;
    st.result.roundtrip_exact =
        (st.decoded.size() == fixture.bytes.size()) &&
        (fixture.bytes.empty() ||
         std::equal(st.decoded.begin(), st.decoded.end(),
                    fixture.bytes.begin()));
}

} // namespace

RunReceipt run_benchmark(const std::vector<CodecSpec> & codecs,
                         const TimingConfig & config) {
    // 1. Validate configuration before touching fixtures.
    std::string why;
    if (!config_valid(config, why)) {
        Fixture fixture;
        const bool fixture_ok = config.fixture_bytes > 0u &&
                                config.fixture_bytes <= kMaxFixtureBytes &&
                                config.fixture_pattern <= 3u;
        if (fixture_ok) {
            FixtureSpec fs;
            fs.seed = config.fixture_seed;
            fs.size = config.fixture_bytes;
            fs.pattern = config.fixture_pattern;
            fixture = make_fixture(fs);
        }
        RunReceipt r = base_receipt(config, fixture_ok ? &fixture : nullptr);
        r.status = Status::Rejected;
        r.status_token = "RED:invalid-config";
        r.notes.push_back("RED:invalid-config: " + why);
        seal_receipt(r);
        return r;
    }

    FixtureSpec fs;
    fs.seed = config.fixture_seed;
    fs.size = config.fixture_bytes;
    fs.pattern = config.fixture_pattern;
    const Fixture fixture = make_fixture(fs);

    // 2. Codec validation and deterministic sorted order.
    if (codecs.empty()) {
        RunReceipt r = base_receipt(config, &fixture);
        r.status = Status::NoData;
        r.status_token = "NODATA:no-codecs";
        r.notes.push_back("NODATA:no-codecs");
        seal_receipt(r);
        return r;
    }
    if (codecs.size() > kMaxCodecs) {
        RunReceipt r = base_receipt(config, &fixture);
        r.status = Status::Rejected;
        r.status_token = "RED:too-many-codecs";
        r.notes.push_back("RED:too-many-codecs");
        seal_receipt(r);
        return r;
    }
    std::vector<CodecSpec> ordered = codecs;
    std::sort(ordered.begin(), ordered.end(),
              [](const CodecSpec & a, const CodecSpec & b) {
                  return a.id < b.id;
              });
    for (size_t i = 0; i < ordered.size(); ++i) {
        if (ordered[i].id.empty()) {
            RunReceipt r = base_receipt(config, &fixture);
            r.status = Status::Rejected;
            r.status_token = "RED:invalid-codec-id";
            r.notes.push_back("RED:invalid-codec-id at sorted index " +
                              std::to_string(i));
            seal_receipt(r);
            return r;
        }
        if (!ordered[i].encode || !ordered[i].decode) {
            RunReceipt r = base_receipt(config, &fixture);
            r.status = Status::Rejected;
            r.status_token = "RED:invalid-codec-callback";
            r.notes.push_back("RED:invalid-codec-callback for id " +
                              ordered[i].id);
            seal_receipt(r);
            return r;
        }
        if (i > 0u && ordered[i].id == ordered[i - 1u].id) {
            RunReceipt r = base_receipt(config, &fixture);
            r.status = Status::Rejected;
            r.status_token = "RED:duplicate-codec-id";
            r.notes.push_back("RED:duplicate-codec-id: " + ordered[i].id);
            seal_receipt(r);
            return r;
        }
    }

    std::string baseline_id = config.baseline_id;
    if (baseline_id.empty()) {
        baseline_id = ordered.front().id;
    } else {
        bool found = false;
        for (const CodecSpec & c : ordered) {
            if (c.id == baseline_id) {
                found = true;
                break;
            }
        }
        if (!found) {
            RunReceipt r = base_receipt(config, &fixture);
            r.status = Status::Rejected;
            r.status_token = "RED:baseline-not-found";
            r.notes.push_back("RED:baseline-not-found: " + baseline_id);
            seal_receipt(r);
            return r;
        }
    }

    RunReceipt receipt = base_receipt(config, &fixture);
    receipt.baseline_id = baseline_id;

    if (config.pin_cpu) {
        std::string pin_note;
        const bool pinned = try_pin_cpu(config.cpu_index, pin_note);
        receipt.cpu_pinned = pinned;
        receipt.environment_note += "; pin=" + pin_note;
    }

    // 3. Seeded schedule.
    const std::vector<ScheduleEntry> schedule = build_schedule(
        ordered.size(), config.rounds, config.measured_iterations,
        config.order_seed);
    receipt.schedule_sha256 = schedule_sha256(schedule);
    if (schedule.empty()) {
        receipt.status = Status::Rejected;
        receipt.status_token = "RED:invalid-schedule";
        receipt.notes.push_back("RED:invalid-schedule");
        seal_receipt(receipt);
        return receipt;
    }

    using clock = std::chrono::steady_clock;
    const clock::time_point budget_start = clock::now();

    // 4. Warmup (per codec, encode then decode), timed separately.
    std::vector<CodecState> states(ordered.size());
    for (size_t ci = 0; ci < ordered.size(); ++ci) {
        CodecState & st = states[ci];
        st.result.id = ordered[ci].id;
        st.result.input_bytes = fixture.size;
        OpTiming & enc = st.result.encode;
        OpTiming & dec = st.result.decode;
        enc.status_token = "NODATA:not-measured";
        dec.status_token = "NODATA:not-measured";

        for (uint32_t w = 0u;
             w < config.warmup_iterations && !st.stopped; ++w) {
            double elapsed = 0.0;
            OpResult ores;
            CallOutcome out = timed_call(
                ordered[ci].encode, fixture.bytes, fixture.size, st.encoded,
                budget_start, config, elapsed, ores);
            if (out != CallOutcome::Ok) {
                note_stop(st, 0, out, ores.error);
                break;
            }
            enc.warmup_samples_ns.push_back(elapsed);
            st.have_encoded = true;
            st.result.encoded_bytes = st.encoded.size();
            st.result.compression_defined = !st.encoded.empty();
            if (st.result.compression_defined) {
                st.result.compression_ratio =
                    static_cast<double>(fixture.size) /
                    static_cast<double>(st.encoded.size());
            }
            account_memory(enc, ores, ordered[ci].declared_memory_bytes,
                           fixture.size);

            out = timed_call(ordered[ci].decode, st.encoded,
                             st.encoded.size(), st.decoded, budget_start,
                             config, elapsed, ores);
            if (out != CallOutcome::Ok) {
                note_stop(st, 1, out, ores.error);
                break;
            }
            dec.warmup_samples_ns.push_back(elapsed);
            st.have_decoded = true;
            account_memory(dec, ores, ordered[ci].declared_memory_bytes,
                           fixture.size);
            check_roundtrip(st, fixture);
        }
    }

    // 5. Measured rounds in seeded shuffled order.
    for (const ScheduleEntry & entry : schedule) {
        if (entry.codec_index >= states.size()) {
            continue;
        }
        CodecState & st = states[entry.codec_index];
        if (st.stopped) {
            continue;
        }
        const CodecSpec & spec = ordered[entry.codec_index];
        OpTiming & enc = st.result.encode;
        OpTiming & dec = st.result.decode;
        for (uint32_t it = 0u; it < entry.iterations && !st.stopped; ++it) {
            double elapsed = 0.0;
            OpResult ores;
            CallOutcome out = timed_call(
                spec.encode, fixture.bytes, fixture.size, st.encoded,
                budget_start, config, elapsed, ores);
            if (out != CallOutcome::Ok) {
                note_stop(st, 0, out, ores.error);
                break;
            }
            enc.measured_samples_ns.push_back(elapsed);
            st.have_encoded = true;
            st.result.encoded_bytes = st.encoded.size();
            st.result.compression_defined = !st.encoded.empty();
            if (st.result.compression_defined) {
                st.result.compression_ratio =
                    static_cast<double>(fixture.size) /
                    static_cast<double>(st.encoded.size());
            } else {
                st.result.compression_ratio = 0.0;
            }
            account_memory(enc, ores, spec.declared_memory_bytes,
                           fixture.size);

            out = timed_call(spec.decode, st.encoded, st.encoded.size(),
                             st.decoded, budget_start, config, elapsed, ores);
            if (out != CallOutcome::Ok) {
                note_stop(st, 1, out, ores.error);
                break;
            }
            dec.measured_samples_ns.push_back(elapsed);
            st.have_decoded = true;
            account_memory(dec, ores, spec.declared_memory_bytes,
                           fixture.size);
            check_roundtrip(st, fixture);
        }
    }

    // 6. Finalize per-codec timings and statuses.
    for (size_t ci = 0; ci < states.size(); ++ci) {
        CodecState & st = states[ci];
        CodecResult & res = st.result;
        finalize_op_timing(res.encode, fixture.size, config.stats);
        finalize_op_timing(res.decode, fixture.size, config.stats);
        if (st.stopped) {
            OpTiming & stop_op =
                st.stop_op == 1 ? res.decode : res.encode;
            stop_op.status = st.stop_rejected ? Status::Rejected : Status::NoData;
            stop_op.status_token = st.stop_token;
            res.status = stop_op.status;
            res.status_token = st.stop_token;
            res.total_median_ns = 0.0;
            res.rank = 0u;
            if (st.stop_op == 0) {
                res.decode.status = Status::NoData;
                if (res.decode.status_token == "NODATA:not-measured" ||
                    res.decode.status_token.empty()) {
                    res.decode.status_token = "NODATA:not-measured";
                }
            }
            continue;
        }
        if (res.encode.status == Status::Rejected ||
            res.decode.status == Status::Rejected) {
            res.status = Status::Rejected;
            res.status_token = res.encode.status == Status::Rejected
                                   ? res.encode.status_token
                                   : res.decode.status_token;
            res.total_median_ns = 0.0;
            res.rank = 0u;
            continue;
        }
        if (res.encode.status == Status::NoData ||
            res.decode.status == Status::NoData) {
            res.status = Status::NoData;
            res.status_token = res.encode.status == Status::NoData
                                   ? res.encode.status_token
                                   : res.decode.status_token;
            res.total_median_ns = 0.0;
            res.rank = 0u;
            continue;
        }
        const double total =
            res.encode.stats.median_ns + res.decode.stats.median_ns;
        if (!std::isfinite(total) || total <= 0.0) {
            res.status = Status::Rejected;
            res.status_token = "RED:nonfinite-time";
            res.total_median_ns = 0.0;
            res.rank = 0u;
            continue;
        }
        res.total_median_ns = total;
        res.status = Status::Ok;
        res.status_token = "OBSERVED";
    }

    // 7. Ranking: Ok codecs by total median ascending, tie broken by id.
    std::vector<size_t> ranked;
    for (size_t ci = 0; ci < states.size(); ++ci) {
        if (states[ci].result.status == Status::Ok) {
            ranked.push_back(ci);
        }
    }
    std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) {
        const CodecResult & ra = states[a].result;
        const CodecResult & rb = states[b].result;
        if (ra.total_median_ns != rb.total_median_ns) {
            return ra.total_median_ns < rb.total_median_ns;
        }
        return ra.id < rb.id;
    });
    uint32_t next_rank = 1u;
    for (size_t idx : ranked) {
        states[idx].result.rank = next_rank++;
    }

    for (CodecState & st : states) {
        receipt.codecs.push_back(st.result);
    }

    // 8. Paired comparisons against baseline.
    const CodecResult * baseline = nullptr;
    for (const CodecResult & c : receipt.codecs) {
        if (c.id == baseline_id) {
            baseline = &c;
            break;
        }
    }
    if (baseline == nullptr || baseline->status != Status::Ok) {
        receipt.notes.push_back("NODATA:baseline-not-measured");
    } else {
        auto sum_samples = [](const std::vector<double> & enc,
                              const std::vector<double> & dec) {
            std::vector<double> out;
            if (enc.size() != dec.size()) {
                return out;
            }
            out.resize(enc.size());
            for (size_t i = 0; i < enc.size(); ++i) {
                out[i] = enc[i] + dec[i];
            }
            return out;
        };
        const std::vector<double> base_total =
            sum_samples(baseline->encode.measured_samples_ns,
                        baseline->decode.measured_samples_ns);
        for (const CodecResult & cand : receipt.codecs) {
            if (cand.id == baseline_id || cand.status != Status::Ok) {
                continue;
            }
            CodecComparison cmp;
            cmp.baseline_id = baseline_id;
            cmp.candidate_id = cand.id;
            cmp.encode = compare_paired(baseline->encode.measured_samples_ns,
                                        cand.encode.measured_samples_ns,
                                        config.compare);
            cmp.decode = compare_paired(baseline->decode.measured_samples_ns,
                                        cand.decode.measured_samples_ns,
                                        config.compare);
            const std::vector<double> cand_total =
                sum_samples(cand.encode.measured_samples_ns,
                            cand.decode.measured_samples_ns);
            cmp.total = compare_paired(base_total, cand_total, config.compare);
            cmp.regression = cmp.encode.regression || cmp.decode.regression ||
                             cmp.total.regression;
            if (cmp.regression) {
                cmp.verdict = "REGRESSION";
            } else if (cmp.total.defined &&
                       cmp.total.verdict == "IMPROVEMENT") {
                cmp.verdict = "IMPROVEMENT";
            } else if (!cmp.total.defined && cmp.encode.defined &&
                       cmp.encode.verdict == "IMPROVEMENT") {
                cmp.verdict = "IMPROVEMENT";
            } else {
                cmp.verdict = "SIMILAR";
            }
            receipt.comparisons.push_back(cmp);
        }
    }

    // 9. Aggregate run-level typed status.
    bool any_ok = false;
    std::string first_rejected;
    std::string first_nodata;
    for (const CodecResult & c : receipt.codecs) {
        if (c.status == Status::Ok) {
            any_ok = true;
        } else if (c.status == Status::Rejected && first_rejected.empty()) {
            first_rejected = c.status_token;
        } else if (c.status == Status::NoData && first_nodata.empty()) {
            first_nodata = c.status_token;
        }
    }
    if (!first_rejected.empty()) {
        receipt.status = Status::Rejected;
        receipt.status_token = first_rejected;
    } else if (!first_nodata.empty()) {
        receipt.status = Status::NoData;
        receipt.status_token = first_nodata;
    } else if (!any_ok) {
        receipt.status = Status::NoData;
        receipt.status_token = "NODATA:no-observed-codecs";
    } else {
        receipt.status = Status::Ok;
        receipt.status_token = "OBSERVED";
    }
    if (receipt.status == Status::Ok) {
        receipt.notes.push_back(
            "OBSERVED: timing statistics are classical CPU measurements on "
            "SYNTHETIC fixtures; see outliers/warmup/noise fields");
    }

    seal_receipt(receipt);
    return receipt;
}

} // namespace kvtiming
} // namespace cyber_llama
