// Clean-room deterministic paired evaluation / statistics harness prototype
// (R133). Classical scalar CPU only: exact/closed-form statistics, seeded
// paired bootstrap, canonical JSON and SHA-256 receipts. Synthetic fixtures
// only; no model-accuracy or physical/quantum claim.

#include "cyber_llama/nextgen_eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace nextgen_eval {

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_note() noexcept {
    return "Lambda-free paired statistics prototype over synthetic fixtures; "
           "classical scalar CPU only; no quantum/physical-spacetime claim; "
           "OBSERVED is an observation token, not a fabricated pass colour.";
}

const char * status_name(EvalStatus status) noexcept {
    switch (status) {
        case EvalStatus::Ok: return "Ok";
        case EvalStatus::NoData: return "NoData";
        case EvalStatus::Rejected: return "Rejected";
    }
    return "NoData";
}

namespace {

bool is_finite(double v) {
    return std::isfinite(v);
}

double clamp_prob(double v) {
    if (!(v > 0.0)) {
        return 0.0;
    }
    if (v > 1.0) {
        return 1.0;
    }
    return v;
}

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8u);
    static const char * kHex = "0123456789abcdef";
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0xFu]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string jstr(const std::string & s) {
    return std::string("\"") + json_escape(s) + "\"";
}

const char * jbool(bool v) {
    return v ? "true" : "false";
}

std::string jnum(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string jint(uint64_t v) {
    return std::to_string(v);
}

std::string jarr_str(const std::vector<std::string> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0u) {
            out.push_back(',');
        }
        out += jstr(v[i]);
    }
    out.push_back(']');
    return out;
}

// ---- SHA-256 ---------------------------------------------------------------

inline uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

const uint32_t kSha256K[64] = {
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
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

std::string sha256_hex_impl(const std::string & bytes) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const uint64_t bit_len = static_cast<uint64_t>(bytes.size()) * 8u;
    std::string data = bytes;
    data.push_back(static_cast<char>(0x80));
    while ((data.size() % 64u) != 56u) {
        data.push_back(static_cast<char>(0));
    }
    for (int i = 7; i >= 0; --i) {
        data.push_back(static_cast<char>((bit_len >> (i * 8)) & 0xffu));
    }

    for (size_t off = 0; off < data.size(); off += 64u) {
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            size_t p = off + i * 4u;
            w[i] = (static_cast<uint32_t>(static_cast<unsigned char>(data[p])) << 24)
                 | (static_cast<uint32_t>(static_cast<unsigned char>(data[p + 1])) << 16)
                 | (static_cast<uint32_t>(static_cast<unsigned char>(data[p + 2])) << 8)
                 | static_cast<uint32_t>(static_cast<unsigned char>(data[p + 3]));
        }
        for (size_t i = 16u; i < 64u; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64u; ++i) {
            uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
            uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64u);
    for (int i = 0; i < 8; ++i) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHex[(h[i] >> shift) & 0xFu]);
        }
    }
    return out;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

void add_unique(std::vector<std::string> & v, const std::string & token) {
    if (std::find(v.begin(), v.end(), token) == v.end()) {
        v.push_back(token);
    }
}

std::string nodata_token(const std::string & reason) {
    return "NODATA:" + reason;
}

std::string red_token(const std::string & reason) {
    return "RED:" + reason;
}

// ---- Special functions -----------------------------------------------------

double normal_cdf(double x) {
    return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

double normal_quantile(double p) {
    if (!(p > 0.0)) {
        return -std::numeric_limits<double>::infinity();
    }
    if (!(p < 1.0)) {
        return std::numeric_limits<double>::infinity();
    }
    double lo = -12.0;
    double hi = 12.0;
    for (int i = 0; i < 120; ++i) {
        double mid = 0.5 * (lo + hi);
        if (normal_cdf(mid) < p) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

long double betacf(long double a, long double b, long double x) {
    const int kMaxIt = 500;
    const long double kEps = 3.0e-15L;
    const long double kFpMin = 1.0e-30L;
    long double qab = a + b;
    long double qap = a + 1.0L;
    long double qam = a - 1.0L;
    long double c = 1.0L;
    long double d = 1.0L - qab * x / qap;
    if (std::fabs(d) < kFpMin) {
        d = kFpMin;
    }
    d = 1.0L / d;
    long double h = d;
    for (int m = 1; m <= kMaxIt; ++m) {
        long double m2 = 2.0L * m;
        long double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0L + aa * d;
        if (std::fabs(d) < kFpMin) {
            d = kFpMin;
        }
        c = 1.0L + aa / c;
        if (std::fabs(c) < kFpMin) {
            c = kFpMin;
        }
        d = 1.0L / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0L + aa * d;
        if (std::fabs(d) < kFpMin) {
            d = kFpMin;
        }
        c = 1.0L + aa / c;
        if (std::fabs(c) < kFpMin) {
            c = kFpMin;
        }
        d = 1.0L / d;
        long double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0L) < kEps) {
            break;
        }
    }
    return h;
}

double reg_inc_beta(double aa, double bb, double xx) {
    if (!(aa > 0.0) || !(bb > 0.0)) {
        return 0.0;
    }
    if (!(xx > 0.0)) {
        return 0.0;
    }
    if (xx >= 1.0) {
        return 1.0;
    }
    long double a = aa;
    long double b = bb;
    long double x = xx;
    long double log_bt = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b)
                       + a * std::log(x) + b * std::log(1.0L - x);
    long double bt = std::exp(log_bt);
    long double val;
    if (x < (a + 1.0L) / (a + b + 2.0L)) {
        val = bt * betacf(a, b, x) / a;
    } else {
        val = 1.0L - bt * betacf(b, a, 1.0L - x) / b;
    }
    double out = static_cast<double>(val);
    if (!(out > 0.0)) {
        return 0.0;
    }
    if (out > 1.0) {
        return 1.0;
    }
    return out;
}

double beta_quantile(double a, double b, double q) {
    if (!(q > 0.0)) {
        return 0.0;
    }
    if (q >= 1.0) {
        return 1.0;
    }
    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < 120; ++i) {
        double mid = 0.5 * (lo + hi);
        if (reg_inc_beta(a, b, mid) < q) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

double t_quantile(double p, double df) {
    if (!(p > 0.0) || !(p < 1.0) || !(df > 0.0)) {
        return 0.0;
    }
    if (p < 0.5) {
        return -t_quantile(1.0 - p, df);
    }
    if (p == 0.5) {
        return 0.0;
    }
    double lo = 0.0;
    double hi = 10000.0;
    for (int i = 0; i < 120; ++i) {
        double mid = 0.5 * (lo + hi);
        if (student_t_cdf(mid, df) < p) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

double binomial_tail_greater(uint64_t k, uint64_t n) {
    // P(Bin(n, 0.5) >= k) = I_{0.5}(k, n-k+1)
    if (k == 0u) {
        return 1.0;
    }
    if (k > n) {
        return 0.0;
    }
    return reg_inc_beta(static_cast<double>(k),
                        static_cast<double>(n - k + 1u), 0.5);
}

double binomial_tail_less_equal(uint64_t k, uint64_t n) {
    // P(Bin(n, 0.5) <= k) = 1 - P(Bin(n,0.5) >= k+1)
    if (k >= n) {
        return 1.0;
    }
    double upper = reg_inc_beta(static_cast<double>(k + 1u),
                                static_cast<double>(n - k), 0.5);
    return clamp_prob(1.0 - upper);
}

// ---- Paired bootstrap PRNG -------------------------------------------------

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

double quantile_sorted(const std::vector<double> & sorted, double q) {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1u) {
        return sorted[0];
    }
    double pos = q * static_cast<double>(sorted.size() - 1u);
    if (pos <= 0.0) {
        return sorted.front();
    }
    if (pos >= static_cast<double>(sorted.size() - 1u)) {
        return sorted.back();
    }
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = lo + 1u;
    double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

std::string kind_name(OutcomeKind kind) {
    switch (kind) {
        case OutcomeKind::Binary: return "binary";
        case OutcomeKind::Categorical: return "categorical";
        case OutcomeKind::Continuous: return "continuous";
    }
    return "unknown";
}

std::string arm_name(Arm arm) {
    return arm == Arm::Control ? "control" : "treatment";
}

std::string canonical_observation_record(const PairedObservation & o) {
    std::string s = "{";
    s += "\"task_id\":" + jstr(o.task_id);
    s += ",\"model_id\":" + jstr(o.model_id);
    s += ",\"feature_id\":" + jstr(o.feature_id);
    s += ",\"item_id\":" + jstr(o.item_id);
    s += ",\"arm\":" + jstr(arm_name(o.arm));
    s += ",\"kind\":" + jstr(kind_name(o.kind));
    s += ",\"correct\":" + std::string(jbool(o.correct));
    s += ",\"category\":" + jstr(o.category);
    s += ",\"value\":" + jnum(o.value);
    s += ",\"item_sha256\":" + jstr(o.item_sha256);
    s += "}";
    return s;
}

std::string dataset_digest_sha256(const std::vector<PairedObservation> & obs) {
    std::vector<std::string> records;
    records.reserve(obs.size());
    for (const auto & o : obs) {
        records.push_back(canonical_observation_record(o));
    }
    std::sort(records.begin(), records.end());
    std::string joined = "[";
    for (size_t i = 0; i < records.size(); ++i) {
        if (i != 0u) {
            joined.push_back(',');
        }
        joined += records[i];
    }
    joined.push_back(']');
    return sha256_hex_impl(joined);
}

// ---- JSON serialization pieces ---------------------------------------------

std::string interval_json(const IntervalResult & x) {
    std::string s = "{";
    s += "\"defined\":" + std::string(jbool(x.defined));
    s += ",\"successes\":" + jint(x.successes);
    s += ",\"n\":" + jint(x.n);
    s += ",\"point\":" + jnum(x.point);
    s += ",\"lower\":" + jnum(x.lower);
    s += ",\"upper\":" + jnum(x.upper);
    s += ",\"alpha\":" + jnum(x.alpha);
    s += ",\"nodata\":" + jstr(x.nodata);
    s += "}";
    return s;
}

std::string mcnemar_json(const McnemarExactResult & m) {
    std::string s = "{";
    s += "\"defined\":" + std::string(jbool(m.defined));
    s += ",\"gain\":" + jint(m.gain);
    s += ",\"loss\":" + jint(m.loss);
    s += ",\"discordant\":" + jint(m.discordant);
    s += ",\"p_two_sided\":" + jnum(m.p_two_sided);
    s += ",\"p_one_sided_greater\":" + jnum(m.p_one_sided_greater);
    s += ",\"p_one_sided_less\":" + jnum(m.p_one_sided_less);
    s += "}";
    return s;
}

std::string paired_t_json(const PairedTResult & t) {
    std::string s = "{";
    s += "\"defined\":" + std::string(jbool(t.defined));
    s += ",\"t_stat\":" + jnum(t.t_stat);
    s += ",\"df\":" + jnum(t.df);
    s += ",\"p_two_sided\":" + jnum(t.p_two_sided);
    s += ",\"mean_difference\":" + jnum(t.mean_difference);
    s += ",\"sd_difference\":" + jnum(t.sd_difference);
    s += ",\"nodata\":" + jstr(t.nodata);
    s += "}";
    return s;
}

std::string bootstrap_json(const BootstrapResult & b) {
    std::string s = "{";
    s += "\"defined\":" + std::string(jbool(b.defined));
    s += ",\"seed\":" + jint(b.seed);
    s += ",\"resamples\":" + jint(b.resamples);
    s += ",\"n\":" + jint(b.n);
    s += ",\"confidence\":" + jnum(b.confidence);
    s += ",\"point\":" + jnum(b.point);
    s += ",\"lower\":" + jnum(b.lower);
    s += ",\"upper\":" + jnum(b.upper);
    s += ",\"nodata\":" + jstr(b.nodata);
    s += "}";
    return s;
}

std::string effect_json(const EffectSizeResult & e) {
    std::string s = "{";
    s += "\"defined\":" + std::string(jbool(e.defined));
    s += ",\"risk_difference_defined\":" + std::string(jbool(e.risk_difference_defined));
    s += ",\"cohens_h_defined\":" + std::string(jbool(e.cohens_h_defined));
    s += ",\"matched_odds_ratio_defined\":" + std::string(jbool(e.matched_odds_ratio_defined));
    s += ",\"mean_difference_defined\":" + std::string(jbool(e.mean_difference_defined));
    s += ",\"cohens_dz_defined\":" + std::string(jbool(e.cohens_dz_defined));
    s += ",\"categorical_defined\":" + std::string(jbool(e.categorical_defined));
    s += ",\"risk_difference\":" + jnum(e.risk_difference);
    s += ",\"cohens_h\":" + jnum(e.cohens_h);
    s += ",\"matched_odds_ratio\":" + jnum(e.matched_odds_ratio);
    s += ",\"matched_odds_ratio_log\":" + jnum(e.matched_odds_ratio_log);
    s += ",\"odds_ratio_haldane_corrected\":" + std::string(jbool(e.odds_ratio_haldane_corrected));
    s += ",\"mean_difference\":" + jnum(e.mean_difference);
    s += ",\"cohens_dz\":" + jnum(e.cohens_dz);
    s += ",\"categorical_agreement\":" + jnum(e.categorical_agreement);
    s += ",\"categorical_change_rate\":" + jnum(e.categorical_change_rate);
    s += ",\"nodata\":" + jstr(e.nodata);
    s += "}";
    return s;
}

std::string tost_json(const TostResult & t) {
    std::string s = "{";
    s += "\"defined\":" + std::string(jbool(t.defined));
    s += ",\"equivalent\":" + std::string(jbool(t.equivalent));
    s += ",\"margin\":" + jnum(t.margin);
    s += ",\"estimate\":" + jnum(t.estimate);
    s += ",\"ci_lower\":" + jnum(t.ci_lower);
    s += ",\"ci_upper\":" + jnum(t.ci_upper);
    s += ",\"p_lower\":" + jnum(t.p_lower);
    s += ",\"p_upper\":" + jnum(t.p_upper);
    s += ",\"alpha\":" + jnum(t.alpha);
    s += ",\"method\":" + jstr(t.method);
    s += ",\"nodata\":" + jstr(t.nodata);
    s += "}";
    return s;
}

std::string power_json(const PowerResult & p) {
    std::string s = "{";
    s += "\"defined\":" + std::string(jbool(p.defined));
    s += ",\"alpha\":" + jnum(p.alpha);
    s += ",\"target_power\":" + jnum(p.target_power);
    s += ",\"assumed_p01\":" + jnum(p.assumed_p01);
    s += ",\"assumed_p10\":" + jnum(p.assumed_p10);
    s += ",\"assumed_delta\":" + jnum(p.assumed_delta);
    s += ",\"assumed_sd\":" + jnum(p.assumed_sd);
    s += ",\"required_pairs\":" + jint(p.required_pairs);
    s += ",\"method\":" + jstr(p.method);
    s += ",\"nodata\":" + jstr(p.nodata);
    s += "}";
    return s;
}

std::string comparison_json(const ComparisonResult & c) {
    std::string s = "{";
    s += "\"task_id\":" + jstr(c.task_id);
    s += ",\"model_id\":" + jstr(c.model_id);
    s += ",\"feature_id\":" + jstr(c.feature_id);
    s += ",\"kind\":" + jstr(kind_name(c.kind));
    s += ",\"status\":" + jstr(status_name(c.status));
    s += ",\"status_token\":" + jstr(c.status_token);
    s += ",\"control_count\":" + jint(c.control_count);
    s += ",\"treatment_count\":" + jint(c.treatment_count);
    s += ",\"paired_count\":" + jint(c.paired_count);
    s += ",\"unpaired_control\":" + jint(c.unpaired_control);
    s += ",\"unpaired_treatment\":" + jint(c.unpaired_treatment);
    s += ",\"duplicate_count\":" + jint(c.duplicate_count);
    s += ",\"n00\":" + jint(c.n00);
    s += ",\"n01\":" + jint(c.n01);
    s += ",\"n10\":" + jint(c.n10);
    s += ",\"n11\":" + jint(c.n11);
    s += ",\"control_success_rate\":" + jnum(c.control_success_rate);
    s += ",\"treatment_success_rate\":" + jnum(c.treatment_success_rate);
    s += ",\"control_mean\":" + jnum(c.control_mean);
    s += ",\"treatment_mean\":" + jnum(c.treatment_mean);
    s += ",\"mean_difference\":" + jnum(c.mean_difference);
    s += ",\"mcnemar\":" + mcnemar_json(c.mcnemar);
    s += ",\"paired_t\":" + paired_t_json(c.paired_t);
    s += ",\"control_wilson\":" + interval_json(c.control_wilson);
    s += ",\"control_clopper_pearson\":" + interval_json(c.control_clopper_pearson);
    s += ",\"treatment_wilson\":" + interval_json(c.treatment_wilson);
    s += ",\"treatment_clopper_pearson\":" + interval_json(c.treatment_clopper_pearson);
    s += ",\"bootstrap_metric\":" + jstr(c.bootstrap_metric);
    s += ",\"bootstrap_ci\":" + bootstrap_json(c.bootstrap_ci);
    s += ",\"effect\":" + effect_json(c.effect);
    s += ",\"tost\":" + tost_json(c.tost);
    s += ",\"power\":" + power_json(c.power);
    s += ",\"category_counts\":[";
    for (size_t i = 0; i < c.category_counts.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        const auto & cc = c.category_counts[i];
        s += "{\"label\":" + jstr(cc.label);
        s += ",\"control\":" + jint(cc.control);
        s += ",\"treatment\":" + jint(cc.treatment) + "}";
    }
    s += "]";
    s += ",\"nodata\":" + jarr_str(c.nodata);
    s += ",\"rejected\":" + jarr_str(c.rejected);
    s += "}";
    return s;
}

struct PairSlot {
    const PairedObservation * control = nullptr;
    const PairedObservation * treatment = nullptr;
};

struct GroupAccum {
    std::map<std::string, PairSlot> items;
    uint64_t control_count = 0;
    uint64_t treatment_count = 0;
    uint64_t duplicates = 0;
    bool has_kind = false;
    bool mixed_kind = false;
    OutcomeKind kind = OutcomeKind::Binary;
};

} // namespace

// ---- Public SHA / manifest helpers -----------------------------------------

std::string sha256_hex(const std::string & bytes) {
    return sha256_hex_impl(bytes);
}

std::string manifest_canonical_json(const HeldOutManifest & manifest) {
    std::string s = "{\"manifest_id\":" + jstr(manifest.manifest_id);
    s += ",\"entries\":[";
    for (size_t i = 0; i < manifest.entries.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        const auto & e = manifest.entries[i];
        s += "{\"item_id\":" + jstr(e.item_id);
        s += ",\"split\":" + jstr(e.split);
        s += ",\"contaminated\":" + std::string(jbool(e.contaminated));
        s += ",\"item_sha256\":" + jstr(e.item_sha256) + "}";
    }
    s += "]}";
    return s;
}

std::string manifest_seal_sha256(const HeldOutManifest & manifest) {
    return sha256_hex_impl(manifest_canonical_json(manifest));
}

// ---- Public statistics -----------------------------------------------------

double mcnemar_exact_one_sided_greater(uint64_t gain, uint64_t loss) {
    uint64_t n = gain + loss;
    return clamp_prob(binomial_tail_greater(gain, n));
}

double mcnemar_exact_one_sided_less(uint64_t gain, uint64_t loss) {
    uint64_t n = gain + loss;
    return clamp_prob(binomial_tail_less_equal(gain, n));
}

double mcnemar_exact_two_sided(uint64_t gain, uint64_t loss) {
    uint64_t n = gain + loss;
    if (n == 0u) {
        return 1.0;
    }
    double pg = binomial_tail_greater(gain, n);
    double pl = binomial_tail_less_equal(gain, n);
    double p = 2.0 * std::min(pg, pl);
    return clamp_prob(p);
}

IntervalResult wilson_interval(uint64_t successes, uint64_t n, double alpha) {
    IntervalResult out;
    out.successes = successes;
    out.n = n;
    out.alpha = alpha;
    if (n == 0u || successes > n) {
        out.nodata = nodata_token("empty-sample");
        return out;
    }
    if (!(alpha > 0.0 && alpha < 1.0)) {
        out.nodata = nodata_token("invalid-alpha");
        return out;
    }
    double p = static_cast<double>(successes) / static_cast<double>(n);
    double z = normal_quantile(1.0 - alpha / 2.0);
    double z2 = z * z;
    double nn = static_cast<double>(n);
    double den = 1.0 + z2 / nn;
    double center = (p + z2 / (2.0 * nn)) / den;
    double half = (z / den) * std::sqrt(p * (1.0 - p) / nn + z2 / (4.0 * nn * nn));
    out.defined = true;
    out.point = p;
    out.lower = clamp_prob(center - half);
    out.upper = clamp_prob(center + half);
    return out;
}

IntervalResult clopper_pearson_interval(uint64_t successes, uint64_t n, double alpha) {
    IntervalResult out;
    out.successes = successes;
    out.n = n;
    out.alpha = alpha;
    if (n == 0u || successes > n) {
        out.nodata = nodata_token("empty-sample");
        return out;
    }
    if (!(alpha > 0.0 && alpha < 1.0)) {
        out.nodata = nodata_token("invalid-alpha");
        return out;
    }
    double nn = static_cast<double>(n);
    double k = static_cast<double>(successes);
    double lo = 0.0;
    double hi = 1.0;
    if (successes > 0u) {
        lo = beta_quantile(k, nn - k + 1.0, alpha / 2.0);
    }
    if (successes < n) {
        hi = beta_quantile(k + 1.0, nn - k, 1.0 - alpha / 2.0);
    }
    out.defined = true;
    out.point = k / nn;
    out.lower = clamp_prob(lo);
    out.upper = clamp_prob(hi);
    return out;
}

BootstrapResult paired_bootstrap_ci(const std::vector<double> & paired_differences,
                                    uint64_t seed, uint32_t resamples, double alpha) {
    BootstrapResult out;
    out.seed = seed;
    out.resamples = resamples;
    out.n = paired_differences.size();
    if (paired_differences.empty()) {
        out.nodata = nodata_token("empty-sample");
        return out;
    }
    if (resamples == 0u) {
        out.nodata = nodata_token("zero-resamples");
        return out;
    }
    if (!(alpha > 0.0 && alpha < 1.0)) {
        out.nodata = nodata_token("invalid-alpha");
        return out;
    }
    for (double v : paired_differences) {
        if (!is_finite(v)) {
            out.nodata = nodata_token("nonfinite-value");
            return out;
        }
    }
    double point = 0.0;
    for (double v : paired_differences) {
        point += v;
    }
    point /= static_cast<double>(paired_differences.size());

    SplitMix64 rng(seed);
    const size_t n = paired_differences.size();
    std::vector<double> means;
    means.reserve(resamples);
    for (uint32_t r = 0; r < resamples; ++r) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            size_t idx = static_cast<size_t>(rng.next() % static_cast<uint64_t>(n));
            sum += paired_differences[idx];
        }
        means.push_back(sum / static_cast<double>(n));
    }
    std::sort(means.begin(), means.end());
    out.defined = true;
    out.confidence = 1.0 - alpha;
    out.point = point;
    out.lower = quantile_sorted(means, alpha / 2.0);
    out.upper = quantile_sorted(means, 1.0 - alpha / 2.0);
    return out;
}

PowerResult required_sample_size_mcnemar(double p01, double p10,
                                         double alpha, double target_power) {
    PowerResult out;
    out.alpha = alpha;
    out.target_power = target_power;
    out.assumed_p01 = p01;
    out.assumed_p10 = p10;
    out.assumed_delta = p01 - p10;
    out.method = "mcnemar-normal-approx";
    if (!is_finite(p01) || !is_finite(p10) || !is_finite(alpha) ||
        !is_finite(target_power)) {
        out.nodata = nodata_token("nonfinite-value");
        return out;
    }
    if (p01 < 0.0 || p10 < 0.0 || p01 > 1.0 || p10 > 1.0 ||
        p01 + p10 > 1.0) {
        out.nodata = nodata_token("invalid-power-assumptions");
        return out;
    }
    if (!(alpha > 0.0 && alpha < 1.0) || !(target_power > 0.0 && target_power < 1.0)) {
        out.nodata = nodata_token("invalid-alpha-or-power");
        return out;
    }
    double delta = p01 - p10;
    if (std::fabs(delta) <= 1.0e-15) {
        out.nodata = nodata_token("zero-effect");
        return out;
    }
    double psi = p01 + p10;
    if (psi <= 0.0) {
        out.nodata = nodata_token("zero-discordance");
        return out;
    }
    double var_alt = psi - delta * delta;
    if (var_alt < 0.0) {
        var_alt = 0.0;
    }
    double z_alpha = normal_quantile(1.0 - alpha / 2.0);
    double z_power = normal_quantile(target_power);
    double num = z_alpha * std::sqrt(psi) + z_power * std::sqrt(var_alt);
    double n_real = (num * num) / (delta * delta);
    if (!is_finite(n_real) || n_real < 0.0) {
        out.nodata = nodata_token("power-nonfinite");
        return out;
    }
    double ceiled = std::ceil(n_real - 1.0e-12);
    out.required_pairs = static_cast<uint64_t>(ceiled);
    out.defined = true;
    return out;
}

PowerResult required_sample_size_paired_means(double delta, double sd,
                                               double alpha, double target_power) {
    PowerResult out;
    out.alpha = alpha;
    out.target_power = target_power;
    out.assumed_delta = delta;
    out.assumed_sd = sd;
    out.method = "paired-means-normal-approx";
    if (!is_finite(delta) || !is_finite(sd) || !is_finite(alpha) ||
        !is_finite(target_power)) {
        out.nodata = nodata_token("nonfinite-value");
        return out;
    }
    if (sd <= 0.0) {
        out.nodata = nodata_token("invalid-power-assumptions");
        return out;
    }
    if (!(alpha > 0.0 && alpha < 1.0) || !(target_power > 0.0 && target_power < 1.0)) {
        out.nodata = nodata_token("invalid-alpha-or-power");
        return out;
    }
    if (std::fabs(delta) <= 1.0e-15) {
        out.nodata = nodata_token("zero-effect");
        return out;
    }
    double z_alpha = normal_quantile(1.0 - alpha / 2.0);
    double z_power = normal_quantile(target_power);
    double ratio = (z_alpha + z_power) * sd / std::fabs(delta);
    double n_real = ratio * ratio;
    if (!is_finite(n_real)) {
        out.nodata = nodata_token("power-nonfinite");
        return out;
    }
    double ceiled = std::ceil(n_real - 1.0e-12);
    out.required_pairs = static_cast<uint64_t>(ceiled);
    out.defined = true;
    return out;
}

double student_t_cdf(double t, double df) {
    if (!(df > 0.0) || !is_finite(t)) {
        return 0.0;
    }
    double x = df / (df + t * t);
    double ib = reg_inc_beta(df / 2.0, 0.5, x);
    if (t >= 0.0) {
        return clamp_prob(1.0 - 0.5 * ib);
    }
    return clamp_prob(0.5 * ib);
}

// ---- Evaluation ------------------------------------------------------------

EvalReceipt evaluate_paired(const EvalRequest & request) {
    EvalReceipt r;
    r.execution_class = execution_class();
    r.scope_note = scope_note();
    r.protocol_id = request.prereg.protocol_id;
    r.prereg_sha256 = request.prereg.prereg_sha256;
    r.producer_id = request.separation.producer_id;
    r.judge_id = request.separation.judge_id;
    r.manifest_id = request.manifest.manifest_id;
    r.alpha = request.prereg.alpha;
    r.equivalence_margin = request.prereg.equivalence_margin;
    r.min_pairs = request.prereg.min_pairs;
    r.bootstrap_resamples = request.prereg.bootstrap_resamples;
    r.bootstrap_seed = request.prereg.bootstrap_seed;
    r.dataset_sha256 = dataset_digest_sha256(request.observations);

    auto finish = [&](EvalStatus st, const std::string & token) {
        r.status = st;
        r.status_token = token;
        r.canonical_json = canonical_json_for(r);
        r.receipt_sha256 = sha256_hex_impl(r.canonical_json);
        return r;
    };

    // 1. Preregistration validation (fail closed on missing/malformed).
    const Preregistration & pr = request.prereg;
    bool prereg_missing = pr.protocol_id.empty() || pr.prereg_sha256.empty();
    bool prereg_invalid =
        !is_hex64(pr.prereg_sha256) || pr.primary_metric.empty() ||
        !is_finite(pr.alpha) || !(pr.alpha > 0.0 && pr.alpha < 1.0) ||
        !is_finite(pr.equivalence_margin) || pr.equivalence_margin < 0.0 ||
        pr.min_pairs == 0u ||
        !is_finite(pr.target_power) || !(pr.target_power > 0.0 && pr.target_power < 1.0) ||
        pr.bootstrap_resamples == 0u ||
        !is_finite(pr.planned_p01) || !is_finite(pr.planned_p10) ||
        pr.planned_p01 < 0.0 || pr.planned_p10 < 0.0 ||
        pr.planned_p01 > 1.0 || pr.planned_p10 > 1.0 ||
        pr.planned_p01 + pr.planned_p10 > 1.0 ||
        !is_finite(pr.planned_continuous_delta) ||
        !is_finite(pr.planned_continuous_sd) ||
        pr.planned_continuous_delta < 0.0 || pr.planned_continuous_sd < 0.0;
    if (prereg_missing) {
        add_unique(r.nodata, nodata_token("missing-prereg"));
        return finish(EvalStatus::NoData, nodata_token("missing-prereg"));
    }
    if (prereg_invalid) {
        add_unique(r.nodata, nodata_token("invalid-prereg"));
        return finish(EvalStatus::NoData, nodata_token("invalid-prereg"));
    }

    // 2. Producer / judge separation.
    if (request.separation.producer_id.empty() || request.separation.judge_id.empty()) {
        add_unique(r.nodata, nodata_token("missing-producer-judge"));
        return finish(EvalStatus::NoData, nodata_token("missing-producer-judge"));
    }
    if (request.separation.producer_id == request.separation.judge_id) {
        add_unique(r.rejected, red_token("producer-equals-judge"));
        return finish(EvalStatus::Rejected, red_token("producer-equals-judge"));
    }

    // 3. Held-out manifest seal / integrity.
    const HeldOutManifest & mf = request.manifest;
    if (mf.manifest_id.empty() || mf.entries.empty()) {
        add_unique(r.nodata, nodata_token("missing-manifest"));
        return finish(EvalStatus::NoData, nodata_token("missing-manifest"));
    }
    std::string computed_seal = manifest_seal_sha256(mf);
    r.manifest_sha256 = computed_seal;
    if (mf.manifest_sha256.empty()) {
        add_unique(r.nodata, nodata_token("manifest-unsealed"));
        return finish(EvalStatus::NoData, nodata_token("manifest-unsealed"));
    }
    if (mf.manifest_sha256 != computed_seal) {
        add_unique(r.rejected, red_token("manifest-tamper"));
        return finish(EvalStatus::Rejected, red_token("manifest-tamper"));
    }
    std::map<std::string, const ManifestEntry *> manifest_map;
    for (const auto & e : mf.entries) {
        if (e.item_id.empty()) {
            add_unique(r.rejected, red_token("manifest-invalid-entry"));
            return finish(EvalStatus::Rejected, red_token("manifest-invalid-entry"));
        }
        if (manifest_map.find(e.item_id) != manifest_map.end()) {
            add_unique(r.rejected, red_token("manifest-duplicate"));
            return finish(EvalStatus::Rejected, red_token("manifest-duplicate"));
        }
        manifest_map[e.item_id] = &e;
    }

    // 4. Observation schema + manifest binding checks.
    if (request.observations.empty()) {
        add_unique(r.nodata, nodata_token("no-observations"));
        return finish(EvalStatus::NoData, nodata_token("no-observations"));
    }
    bool obs_rejected = false;
    bool obs_nodata = false;
    for (const auto & o : request.observations) {
        if (o.task_id.empty() || o.model_id.empty() || o.feature_id.empty() ||
            o.item_id.empty()) {
            add_unique(r.rejected, red_token("invalid-observation"));
            obs_rejected = true;
            continue;
        }
        if (o.kind != OutcomeKind::Binary && o.kind != OutcomeKind::Categorical &&
            o.kind != OutcomeKind::Continuous) {
            add_unique(r.rejected, red_token("invalid-observation-kind"));
            obs_rejected = true;
            continue;
        }
        if (o.arm != Arm::Control && o.arm != Arm::Treatment) {
            add_unique(r.rejected, red_token("invalid-observation-arm"));
            obs_rejected = true;
            continue;
        }
        if (o.kind == OutcomeKind::Categorical && o.category.empty()) {
            add_unique(r.rejected, red_token("invalid-observation"));
            obs_rejected = true;
            continue;
        }
        if (o.kind == OutcomeKind::Continuous && !is_finite(o.value)) {
            add_unique(r.rejected, red_token("nonfinite-value"));
            obs_rejected = true;
            continue;
        }
        auto it = manifest_map.find(o.item_id);
        if (it == manifest_map.end()) {
            add_unique(r.nodata, nodata_token("missing-manifest-entry"));
            obs_nodata = true;
            continue;
        }
        const ManifestEntry & e = *it->second;
        if (e.contaminated) {
            add_unique(r.rejected, red_token("contaminated-item"));
            obs_rejected = true;
        }
        if (e.split != "heldout") {
            add_unique(r.rejected, red_token("heldout-leakage"));
            obs_rejected = true;
        }
        if (!e.item_sha256.empty() && o.item_sha256 != e.item_sha256) {
            add_unique(r.rejected, red_token("item-digest-mismatch"));
            obs_rejected = true;
        }
    }
    if (obs_rejected || obs_nodata) {
        if (obs_rejected) {
            return finish(EvalStatus::Rejected, r.rejected.front());
        }
        return finish(EvalStatus::NoData, r.nodata.front());
    }

    // 5. Group observations by (task, model, feature) and pair by item_id.
    std::map<std::tuple<std::string, std::string, std::string>, GroupAccum> groups;
    for (const auto & o : request.observations) {
        auto key = std::make_tuple(o.task_id, o.model_id, o.feature_id);
        GroupAccum & g = groups[key];
        if (o.arm == Arm::Control) {
            g.control_count += 1u;
        } else {
            g.treatment_count += 1u;
        }
        if (!g.has_kind) {
            g.has_kind = true;
            g.kind = o.kind;
        } else if (g.kind != o.kind) {
            g.mixed_kind = true;
        }
        PairSlot & slot = g.items[o.item_id];
        if (o.arm == Arm::Control) {
            if (slot.control != nullptr) {
                g.duplicates += 1u;
            } else {
                slot.control = &o;
            }
        } else {
            if (slot.treatment != nullptr) {
                g.duplicates += 1u;
            } else {
                slot.treatment = &o;
            }
        }
    }

    EvalStatus agg = EvalStatus::Ok;
    for (const auto & kv : groups) {
        const GroupAccum & g = kv.second;
        ComparisonResult c;
        c.task_id = std::get<0>(kv.first);
        c.model_id = std::get<1>(kv.first);
        c.feature_id = std::get<2>(kv.first);
        c.kind = g.kind;
        c.control_count = g.control_count;
        c.treatment_count = g.treatment_count;
        c.duplicate_count = g.duplicates;

        std::vector<std::pair<const PairedObservation *, const PairedObservation *>> pairs;
        for (const auto & item_kv : g.items) {
            const PairSlot & slot = item_kv.second;
            if (slot.control != nullptr && slot.treatment != nullptr) {
                pairs.emplace_back(slot.control, slot.treatment);
            } else if (slot.control != nullptr) {
                c.unpaired_control += 1u;
            } else if (slot.treatment != nullptr) {
                c.unpaired_treatment += 1u;
            }
        }
        c.paired_count = pairs.size();

        if (c.duplicate_count > 0u) {
            c.status = EvalStatus::Rejected;
            c.status_token = red_token("duplicate-observation");
            add_unique(c.rejected, c.status_token);
        } else if (g.mixed_kind) {
            c.status = EvalStatus::Rejected;
            c.status_token = red_token("mixed-outcome-kinds");
            add_unique(c.rejected, c.status_token);
        } else if (c.unpaired_control > 0u || c.unpaired_treatment > 0u) {
            c.status = EvalStatus::NoData;
            c.status_token = nodata_token("absent-pairs");
            add_unique(c.nodata, c.status_token);
        } else if (c.paired_count < static_cast<uint64_t>(pr.min_pairs)) {
            c.status = EvalStatus::NoData;
            c.status_token = nodata_token("insufficient-pairs");
            add_unique(c.nodata, c.status_token);
        } else {
            c.status = EvalStatus::Ok;
            c.status_token = "OBSERVED";
        }

        if (c.status == EvalStatus::Ok) {
            const size_t n = pairs.size();
            const double nn = static_cast<double>(n);
            const double alpha = pr.alpha;
            const uint64_t seed = pr.bootstrap_seed;
            const uint32_t resamples = pr.bootstrap_resamples;

            if (c.kind == OutcomeKind::Binary) {
                std::vector<double> diffs;
                diffs.reserve(n);
                double ctrl_sum = 0.0;
                double trt_sum = 0.0;
                for (const auto & p : pairs) {
                    bool a = p.first->correct;
                    bool b = p.second->correct;
                    ctrl_sum += a ? 1.0 : 0.0;
                    trt_sum += b ? 1.0 : 0.0;
                    if (a && b) {
                        c.n11 += 1u;
                        diffs.push_back(0.0);
                    } else if (!a && b) {
                        c.n01 += 1u;
                        diffs.push_back(1.0);
                    } else if (a && !b) {
                        c.n10 += 1u;
                        diffs.push_back(-1.0);
                    } else {
                        c.n00 += 1u;
                        diffs.push_back(0.0);
                    }
                }
                c.control_success_rate = ctrl_sum / nn;
                c.treatment_success_rate = trt_sum / nn;
                c.control_mean = c.control_success_rate;
                c.treatment_mean = c.treatment_success_rate;
                c.mean_difference = c.treatment_success_rate - c.control_success_rate;

                c.mcnemar.defined = true;
                c.mcnemar.gain = c.n01;
                c.mcnemar.loss = c.n10;
                c.mcnemar.discordant = c.n01 + c.n10;
                c.mcnemar.p_two_sided = mcnemar_exact_two_sided(c.n01, c.n10);
                c.mcnemar.p_one_sided_greater = mcnemar_exact_one_sided_greater(c.n01, c.n10);
                c.mcnemar.p_one_sided_less = mcnemar_exact_one_sided_less(c.n01, c.n10);

                uint64_t ctrl_succ = c.n10 + c.n11;
                uint64_t trt_succ = c.n01 + c.n11;
                c.control_wilson = wilson_interval(ctrl_succ, n, alpha);
                c.control_clopper_pearson = clopper_pearson_interval(ctrl_succ, n, alpha);
                c.treatment_wilson = wilson_interval(trt_succ, n, alpha);
                c.treatment_clopper_pearson = clopper_pearson_interval(trt_succ, n, alpha);

                c.bootstrap_metric = "risk_difference";
                c.bootstrap_ci = paired_bootstrap_ci(diffs, seed, resamples, alpha);

                EffectSizeResult & e = c.effect;
                e.defined = true;
                e.risk_difference = c.mean_difference;
                e.risk_difference_defined = true;
                double p_c = clamp_prob(c.control_success_rate);
                double p_t = clamp_prob(c.treatment_success_rate);
                e.cohens_h = 2.0 * std::asin(std::sqrt(p_t))
                           - 2.0 * std::asin(std::sqrt(p_c));
                e.cohens_h_defined = true;
                double ga = static_cast<double>(c.n01) + 0.5;
                double lo = static_cast<double>(c.n10) + 0.5;
                e.matched_odds_ratio = ga / lo;
                e.matched_odds_ratio_log = std::log(e.matched_odds_ratio);
                e.matched_odds_ratio_defined = true;
                e.odds_ratio_haldane_corrected = true;

                // Two one-sided tests on the paired risk difference.
                if (pr.equivalence_margin > 0.0) {
                    double psi = static_cast<double>(c.n01 + c.n10) / nn;
                    double var = psi - c.mean_difference * c.mean_difference;
                    if (var < 0.0) {
                        var = 0.0;
                    }
                    double se = std::sqrt(var / nn);
                    TostResult & t = c.tost;
                    t.margin = pr.equivalence_margin;
                    t.estimate = c.mean_difference;
                    t.alpha = alpha;
                    t.method = "paired-wald-normal";
                    if (se > 0.0) {
                        double zcrit = normal_quantile(1.0 - alpha);
                        double stat_lo = (c.mean_difference + pr.equivalence_margin) / se;
                        double stat_hi = (c.mean_difference - pr.equivalence_margin) / se;
                        t.p_lower = clamp_prob(1.0 - normal_cdf(stat_lo));
                        t.p_upper = clamp_prob(normal_cdf(stat_hi));
                        t.ci_lower = c.mean_difference - zcrit * se;
                        t.ci_upper = c.mean_difference + zcrit * se;
                        t.equivalent = (t.p_lower < alpha && t.p_upper < alpha);
                        t.defined = true;
                    } else {
                        t.p_lower = c.mean_difference > -pr.equivalence_margin ? 0.0 : 1.0;
                        t.p_upper = c.mean_difference < pr.equivalence_margin ? 0.0 : 1.0;
                        t.ci_lower = c.mean_difference;
                        t.ci_upper = c.mean_difference;
                        t.equivalent = (t.p_lower < alpha && t.p_upper < alpha);
                        t.defined = true;
                    }
                } else {
                    c.tost.nodata = nodata_token("missing-equivalence-margin");
                    add_unique(c.nodata, c.tost.nodata);
                }

                if (pr.planned_p01 > 0.0 || pr.planned_p10 > 0.0) {
                    c.power = required_sample_size_mcnemar(
                        pr.planned_p01, pr.planned_p10, alpha, pr.target_power);
                } else {
                    c.power.nodata = nodata_token("power-assumptions-missing");
                    add_unique(c.nodata, c.power.nodata);
                }
            } else if (c.kind == OutcomeKind::Continuous) {
                std::vector<double> diffs;
                diffs.reserve(n);
                double sum_c = 0.0;
                double sum_t = 0.0;
                double sum_d = 0.0;
                for (const auto & p : pairs) {
                    double a = p.first->value;
                    double b = p.second->value;
                    sum_c += a;
                    sum_t += b;
                    double d = b - a;
                    diffs.push_back(d);
                    sum_d += d;
                }
                c.control_mean = sum_c / nn;
                c.treatment_mean = sum_t / nn;
                double mean_d = sum_d / nn;
                c.mean_difference = mean_d;
                double var_d = 0.0;
                for (double d : diffs) {
                    double delta = d - mean_d;
                    var_d += delta * delta;
                }
                double sd_d = n > 1u ? std::sqrt(var_d / static_cast<double>(n - 1u)) : 0.0;
                double se = n > 0u ? sd_d / std::sqrt(nn) : 0.0;

                c.bootstrap_metric = "mean_difference";
                c.bootstrap_ci = paired_bootstrap_ci(diffs, seed, resamples, alpha);

                EffectSizeResult & e = c.effect;
                e.defined = true;
                e.mean_difference = mean_d;
                e.mean_difference_defined = true;
                if (sd_d > 0.0) {
                    e.cohens_dz = mean_d / sd_d;
                    e.cohens_dz_defined = true;
                }

                PairedTResult & pt = c.paired_t;
                pt.mean_difference = mean_d;
                pt.sd_difference = sd_d;
                if (n > 1u && sd_d > 0.0) {
                    pt.df = static_cast<double>(n - 1u);
                    pt.t_stat = mean_d / se;
                    double tail = 1.0 - student_t_cdf(std::fabs(pt.t_stat), pt.df);
                    pt.p_two_sided = clamp_prob(2.0 * tail);
                    pt.defined = true;
                } else {
                    pt.nodata = nodata_token("zero-variance");
                    add_unique(c.nodata, pt.nodata);
                }

                if (pr.equivalence_margin > 0.0) {
                    TostResult & t = c.tost;
                    t.margin = pr.equivalence_margin;
                    t.estimate = mean_d;
                    t.alpha = alpha;
                    t.method = "paired-t";
                    if (n > 1u && sd_d > 0.0) {
                        double df = static_cast<double>(n - 1u);
                        double tcrit = t_quantile(1.0 - alpha, df);
                        double stat_lo = (mean_d + pr.equivalence_margin) / se;
                        double stat_hi = (mean_d - pr.equivalence_margin) / se;
                        t.p_lower = clamp_prob(1.0 - student_t_cdf(stat_lo, df));
                        t.p_upper = clamp_prob(student_t_cdf(stat_hi, df));
                        t.ci_lower = mean_d - tcrit * se;
                        t.ci_upper = mean_d + tcrit * se;
                        t.equivalent = (t.p_lower < alpha && t.p_upper < alpha);
                        t.defined = true;
                    } else {
                        t.p_lower = mean_d > -pr.equivalence_margin ? 0.0 : 1.0;
                        t.p_upper = mean_d < pr.equivalence_margin ? 0.0 : 1.0;
                        t.ci_lower = mean_d;
                        t.ci_upper = mean_d;
                        t.equivalent = (t.p_lower < alpha && t.p_upper < alpha);
                        t.defined = true;
                    }
                } else {
                    c.tost.nodata = nodata_token("missing-equivalence-margin");
                    add_unique(c.nodata, c.tost.nodata);
                }

                if (pr.planned_continuous_delta > 0.0 && pr.planned_continuous_sd > 0.0) {
                    c.power = required_sample_size_paired_means(
                        pr.planned_continuous_delta, pr.planned_continuous_sd,
                        alpha, pr.target_power);
                } else {
                    c.power.nodata = nodata_token("power-assumptions-missing");
                    add_unique(c.nodata, c.power.nodata);
                }
            } else {
                // Categorical: paired marginal counts, agreement and a
                // seeded bootstrap CI on the discordance rate. McNemar/TOST
                // are not directly applicable to unordered K-way labels.
                std::map<std::string, std::pair<uint64_t, uint64_t>> counts;
                std::vector<double> changed;
                changed.reserve(n);
                uint64_t agree = 0;
                for (const auto & p : pairs) {
                    const std::string & a = p.first->category;
                    const std::string & b = p.second->category;
                    counts[a].first += 1u;
                    counts[b].second += 1u;
                    bool same = (a == b);
                    if (same) {
                        agree += 1u;
                    }
                    changed.push_back(same ? 0.0 : 1.0);
                }
                for (const auto & ck : counts) {
                    CategoryCount cc;
                    cc.label = ck.first;
                    cc.control = ck.second.first;
                    cc.treatment = ck.second.second;
                    c.category_counts.push_back(cc);
                }
                double agreement = static_cast<double>(agree) / nn;
                double change_rate = 1.0 - agreement;
                c.mean_difference = change_rate;
                c.control_mean = agreement;
                c.treatment_mean = agreement;

                c.bootstrap_metric = "categorical_disagreement_rate";
                c.bootstrap_ci = paired_bootstrap_ci(changed, seed, resamples, alpha);

                EffectSizeResult & e = c.effect;
                e.defined = true;
                e.categorical_agreement = agreement;
                e.categorical_change_rate = change_rate;
                e.categorical_defined = true;

                add_unique(c.nodata, nodata_token("mcnemar-not-applicable-categorical"));
                add_unique(c.nodata, nodata_token("power-not-applicable-categorical"));
                if (pr.equivalence_margin > 0.0) {
                    add_unique(c.nodata, nodata_token("equivalence-not-applicable-categorical"));
                } else {
                    c.tost.nodata = nodata_token("missing-equivalence-margin");
                    add_unique(c.nodata, c.tost.nodata);
                }
            }
        }

        if (c.status == EvalStatus::Rejected) {
            agg = EvalStatus::Rejected;
        } else if (c.status == EvalStatus::NoData && agg != EvalStatus::Rejected) {
            agg = EvalStatus::NoData;
        }
        for (const auto & tok : c.nodata) {
            add_unique(r.nodata, tok);
        }
        for (const auto & tok : c.rejected) {
            add_unique(r.rejected, tok);
        }
        r.comparisons.push_back(c);
    }

    r.status = agg;
    if (agg == EvalStatus::Rejected && !r.rejected.empty()) {
        r.status_token = r.rejected.front();
    } else if (agg == EvalStatus::NoData && !r.nodata.empty()) {
        r.status_token = r.nodata.front();
    } else {
        r.status_token = "OBSERVED";
    }
    r.canonical_json = canonical_json_for(r);
    r.receipt_sha256 = sha256_hex_impl(r.canonical_json);
    return r;
}

// ---- Receipt canonical JSON / verification ---------------------------------

std::string canonical_json_for(const EvalReceipt & receipt) {
    std::string s = "{";
    s += "\"execution_class\":" + jstr(receipt.execution_class);
    s += ",\"scope_note\":" + jstr(receipt.scope_note);
    s += ",\"protocol_id\":" + jstr(receipt.protocol_id);
    s += ",\"prereg_sha256\":" + jstr(receipt.prereg_sha256);
    s += ",\"producer_id\":" + jstr(receipt.producer_id);
    s += ",\"judge_id\":" + jstr(receipt.judge_id);
    s += ",\"manifest_id\":" + jstr(receipt.manifest_id);
    s += ",\"manifest_sha256\":" + jstr(receipt.manifest_sha256);
    s += ",\"dataset_sha256\":" + jstr(receipt.dataset_sha256);
    s += ",\"alpha\":" + jnum(receipt.alpha);
    s += ",\"equivalence_margin\":" + jnum(receipt.equivalence_margin);
    s += ",\"min_pairs\":" + jint(receipt.min_pairs);
    s += ",\"bootstrap_resamples\":" + jint(receipt.bootstrap_resamples);
    s += ",\"bootstrap_seed\":" + jint(receipt.bootstrap_seed);
    s += ",\"status\":" + jstr(status_name(receipt.status));
    s += ",\"status_token\":" + jstr(receipt.status_token);
    s += ",\"nodata\":" + jarr_str(receipt.nodata);
    s += ",\"rejected\":" + jarr_str(receipt.rejected);
    s += ",\"comparisons\":[";
    for (size_t i = 0; i < receipt.comparisons.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        s += comparison_json(receipt.comparisons[i]);
    }
    s += "]}";
    return s;
}

bool verify_receipt(const EvalReceipt & receipt) {
    std::string canonical = canonical_json_for(receipt);
    if (canonical != receipt.canonical_json) {
        return false;
    }
    if (!is_hex64(receipt.receipt_sha256)) {
        return false;
    }
    return sha256_hex_impl(canonical) == receipt.receipt_sha256;
}

} // namespace nextgen_eval
} // namespace cyber_llama
