// Clean-room deterministic learned KV-codec/policy classifier prototype (R234).
// Classical CPU, C++17 standard library only. Synthetic fixtures are labelled.
// See include/cyber_llama/kv_policy_classifier.hpp for the public contract.

#include "cyber_llama/kv_policy_classifier.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace kvpolicy {
namespace {

constexpr size_t kModelMaxEnvelopeBytes = 4u * 1024u * 1024u;
constexpr double kMinStd = 1e-3;

bool finite_num(double v) noexcept {
    return std::isfinite(v) != 0;
}

double clamp01(double v) noexcept {
    if (!(v > 0.0)) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

double clamp_finite(double v, double lo, double hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

std::string fmt_double(double v, int precision = 17) {
    if (v == 0.0) v = 0.0; // canonicalise -0.0
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(precision) << v;
    return oss.str();
}

std::vector<std::string> split_ws(const std::string & line) {
    std::istringstream iss(line);
    iss.imbue(std::locale::classic());
    std::vector<std::string> out;
    std::string tok;
    while (iss >> tok) out.push_back(tok);
    return out;
}

bool parse_double_token(const std::string & tok, double & out) {
    if (tok.empty()) return false;
    std::istringstream iss(tok);
    iss.imbue(std::locale::classic());
    double v = 0.0;
    iss >> v;
    if (!iss || !iss.eof() || !finite_num(v)) return false;
    out = v;
    return true;
}

bool parse_u64_token(const std::string & tok, uint64_t & out) {
    if (tok.empty()) return false;
    uint64_t v = 0;
    for (char ch : tok) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - digit) / 10u) return false;
        v = v * 10u + digit;
    }
    out = v;
    return true;
}

bool parse_uint32_token(const std::string & tok, uint32_t & out) {
    uint64_t v = 0;
    if (!parse_u64_token(tok, v) || v > std::numeric_limits<uint32_t>::max()) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool hex_lower(const std::string & s, size_t expected_len) {
    if (s.size() != expected_len) return false;
    for (char ch : s) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
    }
    return true;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20u) {
                    out += '?';
                } else {
                    out += ch;
                }
                break;
        }
    }
    return out;
}

std::string json_double(double v) {
    if (!finite_num(v)) return "0";
    return fmt_double(v, 12);
}

void set_reason(std::string * reason, const char * text) {
    if (reason) *reason = text;
}

// -----------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (self-contained)
// -----------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    static const uint32_t K[64] = {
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
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24u) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16u) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8u) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

// -----------------------------------------------------------------------------
// Feature / basis helpers
// -----------------------------------------------------------------------------

std::array<double, kKvPolicyFeatureCount> raw_feature_values(
        const KvPolicyFeatures & f) {
    std::array<double, kKvPolicyFeatureCount> x{};
    x[0] = f.effective_rank;
    x[1] = f.energy_concentration;
    x[2] = f.outlier_ratio;
    x[3] = f.entropy;
    x[4] = f.head_sharing;
    x[5] = f.attention_sensitivity;
    x[6] = std::log1p(static_cast<double>(f.block_bytes));
    return x;
}

std::array<double, kKvPolicyFeatureCount> standardize_features(
        const KvPolicyFeatures & f,
        const std::array<double, kKvPolicyFeatureCount> & mean,
        const std::array<double, kKvPolicyFeatureCount> & stdv) {
    const auto raw = raw_feature_values(f);
    std::array<double, kKvPolicyFeatureCount> z{};
    for (size_t j = 0; j < kKvPolicyFeatureCount; ++j) {
        const double sd = (stdv[j] > kMinStd) ? stdv[j] : 1.0;
        z[j] = (raw[j] - mean[j]) / sd;
    }
    return z;
}

// Basis: [1], 7 z terms, 7 z^2 terms, 21 z_i*z_j terms = 36.
std::array<double, kKvPolicyBasisDim> make_basis(
        const std::array<double, kKvPolicyFeatureCount> & z) {
    std::array<double, kKvPolicyBasisDim> b{};
    size_t k = 0;
    b[k++] = 1.0;
    for (size_t j = 0; j < kKvPolicyFeatureCount; ++j) b[k++] = z[j];
    for (size_t j = 0; j < kKvPolicyFeatureCount; ++j) b[k++] = z[j] * z[j];
    for (size_t i = 0; i < kKvPolicyFeatureCount; ++i) {
        for (size_t j = i + 1; j < kKvPolicyFeatureCount; ++j) {
            b[k++] = z[i] * z[j];
        }
    }
    return b;
}

double dot_vec(const double * w, const std::array<double, kKvPolicyBasisDim> & b) {
    double acc = 0.0;
    for (size_t i = 0; i < kKvPolicyBasisDim; ++i) acc += w[i] * b[i];
    return acc;
}

double max_abs_z(const std::array<double, kKvPolicyFeatureCount> & z) {
    double m = 0.0;
    for (double v : z) {
        const double a = std::fabs(v);
        if (a > m) m = a;
    }
    return m;
}

// -----------------------------------------------------------------------------
// Softmax / metrics helpers
// -----------------------------------------------------------------------------

std::array<double, kKvPolicyActionCount> softmax_logits(
        const std::array<double, kKvPolicyActionCount> & logits) {
    double mx = logits[0];
    for (size_t c = 1; c < kKvPolicyActionCount; ++c) {
        if (logits[c] > mx) mx = logits[c];
    }
    std::array<double, kKvPolicyActionCount> p{};
    double sum = 0.0;
    for (size_t c = 0; c < kKvPolicyActionCount; ++c) {
        const double e = std::exp(logits[c] - mx);
        p[c] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !finite_num(sum)) {
        p.fill(1.0 / static_cast<double>(kKvPolicyActionCount));
        return p;
    }
    for (double & v : p) v /= sum;
    return p;
}

std::array<double, kKvPolicyActionCount> model_probabilities(
        const KvPolicyModel & model,
        const std::array<double, kKvPolicyBasisDim> & b,
        double temperature) {
    std::array<double, kKvPolicyActionCount> logits{};
    const double inv_t = (temperature > 0.0 && finite_num(temperature))
                                 ? (1.0 / temperature)
                                 : 1.0;
    for (size_t c = 0; c < kKvPolicyActionCount; ++c) {
        const double * w = &model.clf_weights[c * kKvPolicyBasisDim];
        logits[c] = dot_vec(w, b) * inv_t;
    }
    return softmax_logits(logits);
}

std::array<double, kKvPolicyActionCount> train_probabilities(
        const std::vector<double> & weights,
        const std::array<double, kKvPolicyBasisDim> & b) {
    std::array<double, kKvPolicyActionCount> logits{};
    for (size_t c = 0; c < kKvPolicyActionCount; ++c) {
        const double * w = &weights[c * kKvPolicyBasisDim];
        logits[c] = dot_vec(w, b);
    }
    return softmax_logits(logits);
}

double nll_holdout(const KvPolicyModel & model,
                   const std::vector<size_t> & holdout_idx,
                   const std::vector<KvPolicyRecord> & records,
                   const std::vector<std::array<double, kKvPolicyBasisDim>> & bases,
                   double temperature) {
    if (holdout_idx.empty()) return std::numeric_limits<double>::infinity();
    double nll = 0.0;
    for (size_t idx : holdout_idx) {
        const auto p = model_probabilities(model, bases[idx], temperature);
        const size_t y = static_cast<size_t>(records[idx].action);
        nll -= std::log(std::max(p[y], 1e-12));
    }
    return nll / static_cast<double>(holdout_idx.size());
}

KvPolicyClassificationMetrics compute_classification_metrics(
        const KvPolicyModel & model,
        const std::vector<size_t> & holdout_idx,
        const std::vector<KvPolicyRecord> & records,
        const std::vector<std::array<double, kKvPolicyBasisDim>> & bases,
        double temperature) {
    KvPolicyClassificationMetrics m;
    m.temperature = temperature;
    m.samples = static_cast<uint32_t>(holdout_idx.size());
    if (holdout_idx.empty()) return m;

    std::array<double, 10> bin_conf{};
    std::array<double, 10> bin_acc{};
    std::array<uint32_t, 10> bin_count{};
    double nll = 0.0;
    double conf_sum = 0.0;

    for (size_t idx : holdout_idx) {
        const auto p = model_probabilities(model, bases[idx], temperature);
        const size_t y = static_cast<size_t>(records[idx].action);
        m.support[y] += 1;
        size_t arg = 0;
        double conf = p[0];
        for (size_t c = 1; c < kKvPolicyActionCount; ++c) {
            if (p[c] > p[arg]) {
                arg = c;
                conf = p[c];
            }
        }
        m.predicted[arg] += 1;
        const bool ok = (arg == y);
        if (ok) {
            m.correct += 1;
            m.correct_per_action[y] += 1;
        }
        nll -= std::log(std::max(p[y], 1e-12));
        conf_sum += conf;
        size_t bin = static_cast<size_t>(conf * 10.0);
        if (bin > 9) bin = 9;
        bin_conf[bin] += conf;
        bin_acc[bin] += ok ? 1.0 : 0.0;
        bin_count[bin] += 1;
    }

    const double n = static_cast<double>(m.samples);
    m.accuracy = static_cast<double>(m.correct) / n;
    m.log_loss = nll / n;
    m.mean_confidence = conf_sum / n;

    std::vector<size_t> present;
    for (size_t c = 0; c < kKvPolicyActionCount; ++c) {
        if (m.support[c] > 0) present.push_back(c);
        m.recall[c] = (m.support[c] > 0)
                              ? static_cast<double>(m.correct_per_action[c]) /
                                        static_cast<double>(m.support[c])
                              : 0.0;
    }
    double balanced = 0.0, macro_p = 0.0, macro_r = 0.0, macro_f1 = 0.0;
    for (size_t c : present) {
        const double precision =
                (m.predicted[c] > 0)
                        ? static_cast<double>(m.correct_per_action[c]) /
                                  static_cast<double>(m.predicted[c])
                        : 0.0;
        const double recall = m.recall[c];
        const double f1 = (precision + recall > 0.0)
                                  ? (2.0 * precision * recall / (precision + recall))
                                  : 0.0;
        balanced += recall;
        macro_p += precision;
        macro_r += recall;
        macro_f1 += f1;
    }
    if (!present.empty()) {
        const double k = static_cast<double>(present.size());
        m.balanced_accuracy = balanced / k;
        m.macro_precision = macro_p / k;
        m.macro_recall = macro_r / k;
        m.macro_f1 = macro_f1 / k;
    }

    double ece = 0.0;
    for (size_t i = 0; i < 10; ++i) {
        if (bin_count[i] == 0) continue;
        const double cnt = static_cast<double>(bin_count[i]);
        const double avg_conf = bin_conf[i] / cnt;
        const double avg_acc = bin_acc[i] / cnt;
        ece += (cnt / n) * std::fabs(avg_acc - avg_conf);
    }
    m.ece = ece;
    return m;
}

// -----------------------------------------------------------------------------
// Deterministic ridge regression (normal equations + partial-pivot solve)
// -----------------------------------------------------------------------------

bool solve_linear_system(std::vector<double> A,
                         std::vector<double> b,
                         uint32_t n,
                         std::vector<double> & x) {
    const size_t rows = static_cast<size_t>(n);
    if (A.size() != rows * rows || b.size() != rows) return false;
    std::vector<double> M(rows * (rows + 1), 0.0);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < rows; ++c) M[r * (rows + 1) + c] = A[r * rows + c];
        M[r * (rows + 1) + rows] = b[r];
    }
    for (size_t col = 0; col < rows; ++col) {
        size_t pivot = col;
        double best = std::fabs(M[col * (rows + 1) + col]);
        for (size_t r = col + 1; r < rows; ++r) {
            const double v = std::fabs(M[r * (rows + 1) + col]);
            if (v > best) {
                best = v;
                pivot = r;
            }
        }
        if (!(best > 1e-13) || !finite_num(best)) return false;
        if (pivot != col) {
            for (size_t c = col; c <= rows; ++c) {
                std::swap(M[col * (rows + 1) + c], M[pivot * (rows + 1) + c]);
            }
        }
        const double diag = M[col * (rows + 1) + col];
        for (size_t r = col + 1; r < rows; ++r) {
            const double factor = M[r * (rows + 1) + col] / diag;
            if (factor == 0.0) continue;
            for (size_t c = col; c <= rows; ++c) {
                M[r * (rows + 1) + c] -= factor * M[col * (rows + 1) + c];
            }
        }
    }
    x.assign(rows, 0.0);
    for (size_t ii = rows; ii > 0; --ii) {
        const size_t i = ii - 1;
        double rhs = M[i * (rows + 1) + rows];
        for (size_t c = i + 1; c < rows; ++c) {
            rhs -= M[i * (rows + 1) + c] * x[c];
        }
        const double diag = M[i * (rows + 1) + i];
        if (!(std::fabs(diag) > 1e-14) || !finite_num(diag)) return false;
        x[i] = rhs / diag;
        if (!finite_num(x[i])) return false;
    }
    return true;
}

bool fit_ridge(
        const std::vector<size_t> & indices,
        const std::vector<KvPolicyRecord> & records,
        const std::vector<std::array<double, kKvPolicyBasisDim>> & bases,
        const std::vector<double> & targets,
        double lambda,
        std::vector<double> & weights_out) {
    const size_t B = kKvPolicyBasisDim;
    std::vector<double> A(B * B, 0.0);
    std::vector<double> rhs(B, 0.0);
    for (size_t idx : indices) {
        const double w = records[idx].weight;
        const auto & b = bases[idx];
        for (size_t r = 0; r < B; ++r) {
            rhs[r] += w * b[r] * targets[idx];
            for (size_t c = 0; c < B; ++c) A[r * B + c] += w * b[r] * b[c];
        }
    }
    for (size_t r = 0; r < B; ++r) {
        A[r * B + r] += (r == 0 ? 1e-9 : lambda);
    }
    return solve_linear_system(A, rhs, static_cast<uint32_t>(B), weights_out);
}

// -----------------------------------------------------------------------------
// Model validation and serialization helpers
// -----------------------------------------------------------------------------

void append_u32s(std::ostringstream & oss,
                 const uint32_t * values,
                 size_t count) {
    for (size_t i = 0; i < count; ++i) oss << ' ' << values[i];
    oss << '\n';
}


void append_doubles(std::ostringstream & oss,
                    const double * values,
                    size_t count) {
    for (size_t i = 0; i < count; ++i) oss << ' ' << fmt_double(values[i]);
    oss << '\n';
}

std::string build_model_body(const KvPolicyModel & m) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "schema kv_policy_linear_softmax\n";
    oss << "version " << m.schema_version << '\n';
    oss << "dims " << m.feature_dim << ' ' << m.action_count << ' ' << m.basis_dim << '\n';
    oss << "config " << fmt_double(m.holdout_fraction) << ' '
        << fmt_double(m.calibration_safety) << ' '
        << fmt_double(m.error_margin) << ' '
        << fmt_double(m.ood_z_threshold) << ' '
        << (m.class_weight_balanced ? 1 : 0) << '\n';
    oss << "temperature " << fmt_double(m.classifier_temperature) << '\n';
    oss << "norm_mean"; append_doubles(oss, m.norm_mean.data(), m.norm_mean.size());
    oss << "norm_std"; append_doubles(oss, m.norm_std.data(), m.norm_std.size());
    oss << "train_counts"; append_u32s(oss, m.train_counts.data(), m.train_counts.size());
    oss << "holdout_counts"; append_u32s(oss, m.holdout_counts.data(), m.holdout_counts.size());
    oss << "observed";
    for (size_t i = 0; i < kKvPolicyActionCount; ++i) {
        oss << ' ' << static_cast<unsigned>(m.observed[i]);
    }
    oss << '\n';
    oss << "error_scale"; append_doubles(oss, m.error_scale.data(), m.error_scale.size());

    for (size_t i = 0; i < kKvPolicyActionCount; ++i) {
        const auto & c = m.calibration[i];
        oss << "calibration " << i << ' ' << (c.observed ? 1 : 0) << ' '
            << c.train_records << ' ' << c.holdout_records << ' '
            << fmt_double(c.error_scale) << ' '
            << fmt_double(c.error_mae) << ' '
            << fmt_double(c.error_rmse) << ' '
            << fmt_double(c.bytes_ratio_mae) << '\n';
    }

    const auto & cm = m.clf_metrics;
    oss << "metrics_summary " << cm.samples << ' ' << cm.correct << ' '
        << fmt_double(cm.accuracy) << ' ' << fmt_double(cm.balanced_accuracy) << ' '
        << fmt_double(cm.macro_precision) << ' ' << fmt_double(cm.macro_recall) << ' '
        << fmt_double(cm.macro_f1) << ' ' << fmt_double(cm.log_loss) << ' '
        << fmt_double(cm.ece) << ' ' << fmt_double(cm.mean_confidence) << ' '
        << fmt_double(cm.temperature) << '\n';
    oss << "metrics_support"; append_u32s(oss, cm.support.data(), cm.support.size());
    oss << "metrics_predicted"; append_u32s(oss, cm.predicted.data(), cm.predicted.size());
    oss << "metrics_correct"; append_u32s(oss, cm.correct_per_action.data(), cm.correct_per_action.size());
    oss << "metrics_recall"; append_doubles(oss, cm.recall.data(), cm.recall.size());
    oss << "metrics_class_weight"; append_doubles(oss, cm.class_weight.data(), cm.class_weight.size());

    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        oss << "reg_error " << a;
        append_doubles(oss, &m.reg_error[a * kKvPolicyBasisDim], kKvPolicyBasisDim);
    }
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        oss << "reg_bytes " << a;
        append_doubles(oss, &m.reg_bytes[a * kKvPolicyBasisDim], kKvPolicyBasisDim);
    }
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        oss << "clf_weights " << a;
        append_doubles(oss, &m.clf_weights[a * kKvPolicyBasisDim], kKvPolicyBasisDim);
    }
    oss << "end\n";
    return oss.str();
}

struct LineReader {
    std::vector<std::string> lines;
    size_t pos = 0;
    bool next(std::vector<std::string> & out) {
        if (pos >= lines.size()) return false;
        out = split_ws(lines[pos++]);
        return true;
    }
};

bool parse_counted_doubles(const std::vector<std::string> & tok,
                           const char * key,
                           size_t expected,
                           double * out) {
    if (tok.size() != expected + 1 || tok[0] != key) return false;
    for (size_t i = 0; i < expected; ++i) {
        double v = 0.0;
        if (!parse_double_token(tok[i + 1], v)) return false;
        out[i] = v;
    }
    return true;
}

bool parse_counted_u32s(const std::vector<std::string> & tok,
                        const char * key,
                        size_t expected,
                        uint32_t * out) {
    if (tok.size() != expected + 1 || tok[0] != key) return false;
    for (size_t i = 0; i < expected; ++i) {
        uint32_t v = 0;
        if (!parse_uint32_token(tok[i + 1], v)) return false;
        out[i] = v;
    }
    return true;
}

KvPolicyStatus parse_model_body(const std::string & body,
                                KvPolicyModel & out,
                                std::string * reason) {
    if (body.empty() || body.back() != '\n') {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    LineReader lr;
    size_t start = 0;
    while (start < body.size()) {
        const size_t nl = body.find('\n', start);
        if (nl == std::string::npos) {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        lr.lines.push_back(body.substr(start, nl - start));
        start = nl + 1;
    }
    const size_t expected_lines = 66;
    if (lr.lines.size() != expected_lines) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }

    out = KvPolicyModel();
    std::vector<std::string> tok;

    if (!lr.next(tok) || tok.size() != 2 || tok[0] != "schema" ||
        tok[1] != "kv_policy_linear_softmax") {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    if (!lr.next(tok) || tok.size() != 2 || tok[0] != "version") {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    uint32_t version = 0;
    if (!parse_uint32_token(tok[1], version)) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    if (version != kKvPolicySchemaVersion) {
        set_reason(reason, "RED:unsupported-version");
        return KvPolicyStatus::RedUnsupportedVersion;
    }
    out.schema_version = version;

    if (!lr.next(tok) || tok.size() != 4 || tok[0] != "dims") {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    uint32_t dims[3] = {0, 0, 0};
    for (size_t i = 0; i < 3; ++i) {
        if (!parse_uint32_token(tok[i + 1], dims[i])) {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
    }
    if (dims[0] != kKvPolicyFeatureCount || dims[1] != kKvPolicyActionCount ||
        dims[2] != kKvPolicyBasisDim) {
        set_reason(reason, "RED:invalid-model");
        return KvPolicyStatus::RedInvalidModel;
    }
    out.feature_dim = dims[0];
    out.action_count = dims[1];
    out.basis_dim = dims[2];

    if (!lr.next(tok) || tok.size() != 6 || tok[0] != "config") {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    double cfg_d[3] = {0, 0, 0};
    for (size_t i = 0; i < 3; ++i) {
        if (!parse_double_token(tok[i + 1], cfg_d[i])) {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
    }
    out.holdout_fraction = cfg_d[0];
    out.calibration_safety = cfg_d[1];
    out.error_margin = cfg_d[2];
    if (!parse_double_token(tok[4], out.ood_z_threshold)) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    uint32_t balanced = 0;
    if (!parse_uint32_token(tok[5], balanced) || balanced > 1) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    out.class_weight_balanced = (balanced == 1);

    if (!lr.next(tok) || tok.size() != 2 || tok[0] != "temperature" ||
        !parse_double_token(tok[1], out.classifier_temperature)) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    if (!lr.next(tok) || !parse_counted_doubles(tok, "norm_mean",
                                                kKvPolicyFeatureCount, out.norm_mean.data())) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    if (!lr.next(tok) || !parse_counted_doubles(tok, "norm_std",
                                                kKvPolicyFeatureCount, out.norm_std.data())) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    if (!lr.next(tok) || !parse_counted_u32s(tok, "train_counts",
                                             kKvPolicyActionCount, out.train_counts.data())) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    if (!lr.next(tok) || !parse_counted_u32s(tok, "holdout_counts",
                                             kKvPolicyActionCount, out.holdout_counts.data())) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    if (!lr.next(tok) || tok.size() != kKvPolicyActionCount + 1 || tok[0] != "observed") {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    for (size_t i = 0; i < kKvPolicyActionCount; ++i) {
        uint32_t v = 0;
        if (!parse_uint32_token(tok[i + 1], v) || v > 1) {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        out.observed[i] = static_cast<uint8_t>(v);
    }
    if (!lr.next(tok) || !parse_counted_doubles(tok, "error_scale",
                                                kKvPolicyActionCount, out.error_scale.data())) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }

    for (size_t i = 0; i < kKvPolicyActionCount; ++i) {
        if (!lr.next(tok) || tok.size() != 9 || tok[0] != "calibration") {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        uint32_t index = 0, obs = 0, tr = 0, ho = 0;
        double vals[4] = {0, 0, 0, 0};
        if (!parse_uint32_token(tok[1], index) || index != i ||
            !parse_uint32_token(tok[2], obs) || obs > 1 ||
            !parse_uint32_token(tok[3], tr) ||
            !parse_uint32_token(tok[4], ho) ||
            !parse_double_token(tok[5], vals[0]) ||
            !parse_double_token(tok[6], vals[1]) ||
            !parse_double_token(tok[7], vals[2]) ||
            !parse_double_token(tok[8], vals[3])) {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        auto & c = out.calibration[i];
        c.observed = (obs == 1);
        c.train_records = tr;
        c.holdout_records = ho;
        c.error_scale = vals[0];
        c.error_mae = vals[1];
        c.error_rmse = vals[2];
        c.bytes_ratio_mae = vals[3];
    }

    if (!lr.next(tok) || tok.size() != 12 || tok[0] != "metrics_summary") {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    auto & cm = out.clf_metrics;
    uint32_t samples = 0, correct = 0;
    double summary[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (!parse_uint32_token(tok[1], samples) ||
        !parse_uint32_token(tok[2], correct)) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    for (size_t i = 0; i < 9; ++i) {
        if (!parse_double_token(tok[3 + i], summary[i])) {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
    }
    cm.samples = samples;
    cm.correct = correct;
    cm.accuracy = summary[0];
    cm.balanced_accuracy = summary[1];
    cm.macro_precision = summary[2];
    cm.macro_recall = summary[3];
    cm.macro_f1 = summary[4];
    cm.log_loss = summary[5];
    cm.ece = summary[6];
    cm.mean_confidence = summary[7];
    cm.temperature = summary[8];

    if (!lr.next(tok) || !parse_counted_u32s(tok, "metrics_support",
                                             kKvPolicyActionCount, cm.support.data()) ||
        !lr.next(tok) || !parse_counted_u32s(tok, "metrics_predicted",
                                             kKvPolicyActionCount, cm.predicted.data()) ||
        !lr.next(tok) || !parse_counted_u32s(tok, "metrics_correct",
                                             kKvPolicyActionCount, cm.correct_per_action.data()) ||
        !lr.next(tok) || !parse_counted_doubles(tok, "metrics_recall",
                                                kKvPolicyActionCount, cm.recall.data()) ||
        !lr.next(tok) || !parse_counted_doubles(tok, "metrics_class_weight",
                                                kKvPolicyActionCount, cm.class_weight.data())) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }

    out.reg_error.assign(kKvPolicyActionCount * kKvPolicyBasisDim, 0.0);
    out.reg_bytes.assign(kKvPolicyActionCount * kKvPolicyBasisDim, 0.0);
    out.clf_weights.assign(kKvPolicyActionCount * kKvPolicyBasisDim, 0.0);

    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        if (!lr.next(tok) || tok.size() != kKvPolicyBasisDim + 2 ||
            tok[0] != "reg_error") {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        uint32_t idx = 0;
        if (!parse_uint32_token(tok[1], idx) || idx != a) {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        for (size_t d = 0; d < kKvPolicyBasisDim; ++d) {
            if (!parse_double_token(tok[d + 2], out.reg_error[a * kKvPolicyBasisDim + d])) {
                set_reason(reason, "NODATA:malformed-model");
                return KvPolicyStatus::NoDataMalformedModel;
            }
        }
    }
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        if (!lr.next(tok) || tok.size() != kKvPolicyBasisDim + 2 ||
            tok[0] != "reg_bytes") {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        uint32_t idx = 0;
        if (!parse_uint32_token(tok[1], idx) || idx != a) {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        for (size_t d = 0; d < kKvPolicyBasisDim; ++d) {
            if (!parse_double_token(tok[d + 2], out.reg_bytes[a * kKvPolicyBasisDim + d])) {
                set_reason(reason, "NODATA:malformed-model");
                return KvPolicyStatus::NoDataMalformedModel;
            }
        }
    }
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        if (!lr.next(tok) || tok.size() != kKvPolicyBasisDim + 2 ||
            tok[0] != "clf_weights") {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        uint32_t idx = 0;
        if (!parse_uint32_token(tok[1], idx) || idx != a) {
            set_reason(reason, "NODATA:malformed-model");
            return KvPolicyStatus::NoDataMalformedModel;
        }
        for (size_t d = 0; d < kKvPolicyBasisDim; ++d) {
            if (!parse_double_token(tok[d + 2], out.clf_weights[a * kKvPolicyBasisDim + d])) {
                set_reason(reason, "NODATA:malformed-model");
                return KvPolicyStatus::NoDataMalformedModel;
            }
        }
    }
    if (!lr.next(tok) || tok.size() != 1 || tok[0] != "end" || lr.pos != lr.lines.size()) {
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    if (!kv_policy_model_valid(out, reason)) {
        return KvPolicyStatus::RedInvalidModel;
    }
    return KvPolicyStatus::Ok;
}

bool extract_line(const std::string & s, size_t & pos, std::string & line) {
    if (pos >= s.size()) return false;
    const size_t nl = s.find('\n', pos);
    if (nl == std::string::npos) return false;
    line = s.substr(pos, nl - pos);
    pos = nl + 1;
    return true;
}

void finalize_decision(KvPolicyDecision & d) {
    d.action_name = kv_policy_action_name(d.action);
    d.action_config = kv_policy_action_config(d.action);
    d.canonical_json = kv_policy_decision_receipt_json(d);
    d.receipt_sha256 = sha256_hex(d.canonical_json);
}

KvPolicyDecision failed_decision(KvPolicyStatus status,
                                 const KvPolicyModel * model,
                                 const std::string & model_sha) {
    KvPolicyDecision d;
    d.status = status;
    d.reason = kv_policy_status_reason(status);
    d.allowed = false;
    d.used_fallback = false;
    d.action = KvPolicyActionId::Lossless;
    d.model_sha256 = model ? model_sha : std::string();
    (void)model;
    finalize_decision(d);
    return d;
}

KvPolicyActionId heuristic_action(const KvPolicyFeatures & f) {
    if (f.effective_rank < 0.30 && f.energy_concentration > 0.55) {
        return KvPolicyActionId::SpectralLowRank;
    }
    if (f.entropy > 0.80) return KvPolicyActionId::Quant6;
    return KvPolicyActionId::Quant4;
}

KvPolicyStatus validate_eval_inputs(const std::vector<KvPolicySample> & samples,
                                    double error_budget,
                                    std::string * reason) {
    if (!finite_num(error_budget) || error_budget < 0.0 || error_budget > 1.0) {
        set_reason(reason, "NODATA:invalid-budget");
        return KvPolicyStatus::NoDataInvalidBudget;
    }
    if (samples.empty()) {
        set_reason(reason, "NODATA:insufficient-records");
        return KvPolicyStatus::NoDataInsufficient;
    }
    for (const auto & s : samples) {
        if (!kv_policy_sample_valid(s, reason)) {
            if (reason && reason->rfind("NODATA:non-finite", 0) == 0) {
                return KvPolicyStatus::NoDataNonFinite;
            }
            set_reason(reason, "NODATA:malformed-record");
            return KvPolicyStatus::NoDataMalformedRecord;
        }
    }
    return KvPolicyStatus::Ok;
}

void accumulate_eval(const KvPolicySample & s,
                     KvPolicyActionId action,
                     bool fallback,
                     double confidence,
                     double budget,
                     KvPolicyEvalMetrics & m,
                     double & error_sum,
                     double & bytes_sum,
                     uint64_t & raw_sum,
                     uint64_t & enc_sum) {
    const size_t a = static_cast<size_t>(action);
    const double actual_err = s.measured_error[a];
    const uint64_t actual_bytes = s.measured_bytes[a];
    ++m.samples;
    ++m.action_counts[a];
    if (action == KvPolicyActionId::Lossless) ++m.lossless_count;
    if (fallback) ++m.fallback_count;
    if (actual_err > budget + 1e-12) ++m.budget_violations;
    error_sum += actual_err;
    bytes_sum += static_cast<double>(actual_bytes);
    raw_sum += s.features.block_bytes;
    enc_sum += actual_bytes;
    m.avg_confidence += confidence;
}

} // namespace

// =============================================================================
// Public API
// =============================================================================

const char * kv_policy_execution_class() noexcept {
    return "classical-cpu";
}

const char * kv_policy_scope_note() noexcept {
    return "SYNTHETIC-MODEL; classical CPU; no quantum claim";
}

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t i = 0;
    while (i + 64 <= len) {
        sha256_transform(state, data + i);
        i += 64;
    }
    uint8_t block[128] = {0};
    const size_t rem = len - i;
    if (rem > 0 && data) {
        std::memcpy(block, data + i, rem);
    }
    block[rem] = 0x80u;
    const size_t pad_len = (rem < 56) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    for (int b = 0; b < 8; ++b) {
        block[pad_len - 1 - static_cast<size_t>(b)] =
                static_cast<uint8_t>((bit_len >> (8u * b)) & 0xffu);
    }
    sha256_transform(state, block);
    if (pad_len == 128) sha256_transform(state, block + 64);
    for (int w = 0; w < 8; ++w) {
        out[w * 4] = static_cast<uint8_t>((state[w] >> 24u) & 0xffu);
        out[w * 4 + 1] = static_cast<uint8_t>((state[w] >> 16u) & 0xffu);
        out[w * 4 + 2] = static_cast<uint8_t>((state[w] >> 8u) & 0xffu);
        out[w * 4 + 3] = static_cast<uint8_t>(state[w] & 0xffu);
    }
}

std::string hex_digest(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2] = hex[(digest[i] >> 4u) & 0x0fu];
        out[i * 2 + 1] = hex[digest[i] & 0x0fu];
    }
    return out;
}

std::string sha256_hex(const std::string & bytes) {
    uint8_t digest[32];
    sha256_bytes(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), digest);
    return hex_digest(digest);
}

uint64_t fnv1a64(const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string fnv1a64_hex(const std::string & bytes) {
    const uint64_t h = fnv1a64(bytes.data(), bytes.size());
    static const char * hex = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 0; i < 16; ++i) {
        out[15 - i] = hex[(h >> (4 * i)) & 0x0fu];
    }
    return out;
}

const char * kv_policy_status_reason(KvPolicyStatus status) noexcept {
    switch (status) {
        case KvPolicyStatus::Ok: return "OK";
        case KvPolicyStatus::FallbackLossless: return "OK:fallback-lossless";
        case KvPolicyStatus::FallbackOod: return "OK:fallback-ood";
        case KvPolicyStatus::FallbackLowConfidence: return "OK:fallback-low-confidence";
        case KvPolicyStatus::FallbackNoFeasible: return "OK:fallback-no-feasible";
        case KvPolicyStatus::NoDataInsufficient: return "NODATA:insufficient-records";
        case KvPolicyStatus::NoDataClassSamples: return "NODATA:insufficient-class-samples";
        case KvPolicyStatus::NoDataHoldout: return "NODATA:insufficient-holdout";
        case KvPolicyStatus::NoDataMalformedRecord: return "NODATA:malformed-record";
        case KvPolicyStatus::NoDataNonFinite: return "NODATA:non-finite";
        case KvPolicyStatus::NoDataInvalidFeature: return "NODATA:invalid-feature";
        case KvPolicyStatus::NoDataInvalidBudget: return "NODATA:invalid-budget";
        case KvPolicyStatus::NoDataInvalidConfig: return "NODATA:invalid-config";
        case KvPolicyStatus::NoDataEmptyModel: return "NODATA:empty-model";
        case KvPolicyStatus::NoDataMalformedModel: return "NODATA:malformed-model";
        case KvPolicyStatus::RedInvalidModel: return "RED:invalid-model";
        case KvPolicyStatus::RedChecksumMismatch: return "RED:checksum-mismatch";
        case KvPolicyStatus::RedShaMismatch: return "RED:sha-mismatch";
        case KvPolicyStatus::RedUnsupportedVersion: return "RED:unsupported-version";
        case KvPolicyStatus::RedModelTooLarge: return "RED:model-too-large";
        case KvPolicyStatus::RedTooManyRecords: return "RED:too-many-records";
        case KvPolicyStatus::RedMalformedEnvelope: return "RED:malformed-envelope";
        case KvPolicyStatus::RedSerialization: return "RED:serialization-failed";
    }
    return "RED:unknown-status";
}

bool kv_policy_status_usable(KvPolicyStatus status) noexcept {
    return status == KvPolicyStatus::Ok ||
           status == KvPolicyStatus::FallbackLossless ||
           status == KvPolicyStatus::FallbackOod ||
           status == KvPolicyStatus::FallbackLowConfidence ||
           status == KvPolicyStatus::FallbackNoFeasible;
}

bool kv_policy_status_is_nodata(KvPolicyStatus status) noexcept {
    return static_cast<int32_t>(status) <= -1 && static_cast<int32_t>(status) >= -10;
}

bool kv_policy_status_is_red(KvPolicyStatus status) noexcept {
    return static_cast<int32_t>(status) <= -11;
}

// -----------------------------------------------------------------------------
// Actions
// -----------------------------------------------------------------------------

namespace {

struct ActionMeta {
    KvPolicyActionId id;
    const char * name;
    const char * config;
    uint8_t quant_bits;
    uint8_t rank;
    bool lossless;
};

const ActionMeta kActionMeta[kKvPolicyActionCount] = {
    {KvPolicyActionId::Lossless, "lossless", "kind=lossless;bits=0;rank=0;feedback=0;composed=0", 0, 0, true},
    {KvPolicyActionId::Quant2, "quant2", "kind=quant;bits=2;rank=0;feedback=0;composed=0", 2, 0, false},
    {KvPolicyActionId::Quant3, "quant3", "kind=quant;bits=3;rank=0;feedback=0;composed=0", 3, 0, false},
    {KvPolicyActionId::Quant4, "quant4", "kind=quant;bits=4;rank=0;feedback=0;composed=0", 4, 0, false},
    {KvPolicyActionId::Quant6, "quant6", "kind=quant;bits=6;rank=0;feedback=0;composed=0", 6, 0, false},
    {KvPolicyActionId::Quant8, "quant8", "kind=quant;bits=8;rank=0;feedback=0;composed=0", 8, 0, false},
    {KvPolicyActionId::SpectralLowRank, "spectral_low_rank", "kind=spectral;bits=0;rank=8;feedback=0;composed=0", 0, 8, false},
    {KvPolicyActionId::TensorTrain, "tensor_train", "kind=tensor;bits=0;rank=4;feedback=0;composed=0", 0, 4, false},
    {KvPolicyActionId::HeadSharing, "head_sharing", "kind=head-sharing;bits=0;rank=0;feedback=0;composed=0", 0, 0, false},
    {KvPolicyActionId::Dictionary, "dictionary", "kind=dictionary;bits=0;rank=0;feedback=0;composed=0", 0, 0, false},
    {KvPolicyActionId::ErrorFeedback, "error_feedback", "kind=error-feedback;bits=4;rank=0;feedback=1;composed=0", 4, 0, false},
    {KvPolicyActionId::Composed, "composed", "kind=composed;bits=4;rank=8;feedback=1;composed=1", 4, 8, false},
};

} // namespace

const char * kv_policy_action_name(KvPolicyActionId action) noexcept {
    return kv_policy_action_valid(action)
                   ? kActionMeta[static_cast<size_t>(action)].name
                   : "invalid";
}

std::string kv_policy_action_config(KvPolicyActionId action) {
    if (!kv_policy_action_valid(action)) return "kind=invalid";
    return kActionMeta[static_cast<size_t>(action)].config;
}

uint8_t kv_policy_action_quant_bits(KvPolicyActionId action) noexcept {
    return kv_policy_action_valid(action)
                   ? kActionMeta[static_cast<size_t>(action)].quant_bits
                   : 0;
}

uint8_t kv_policy_action_rank(KvPolicyActionId action) noexcept {
    return kv_policy_action_valid(action)
                   ? kActionMeta[static_cast<size_t>(action)].rank
                   : 0;
}

bool kv_policy_action_valid(KvPolicyActionId action) noexcept {
    return static_cast<uint32_t>(action) < kKvPolicyActionCount;
}

bool kv_policy_action_from_name(const std::string & name, KvPolicyActionId & out) noexcept {
    for (size_t i = 0; i < kKvPolicyActionCount; ++i) {
        if (name == kActionMeta[i].name) {
            out = kActionMeta[i].id;
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Validation
// -----------------------------------------------------------------------------

bool kv_policy_features_valid(const KvPolicyFeatures & f,
                              std::string * reason) noexcept {
    const double vals[6] = {
        f.effective_rank, f.energy_concentration, f.outlier_ratio,
        f.entropy, f.head_sharing, f.attention_sensitivity
    };
    for (double v : vals) {
        if (!finite_num(v)) {
            set_reason(reason, "NODATA:non-finite");
            return false;
        }
    }
    for (double v : vals) {
        if (v < 0.0 || v > 1.0) {
            set_reason(reason, "NODATA:invalid-feature");
            return false;
        }
    }
    if (f.block_bytes == 0) {
        set_reason(reason, "NODATA:invalid-feature");
        return false;
    }
    return true;
}

bool kv_policy_record_valid(const KvPolicyRecord & r,
                            std::string * reason) noexcept {
    if (!kv_policy_features_valid(r.features, reason)) return false;
    if (!kv_policy_action_valid(r.action)) {
        set_reason(reason, "NODATA:malformed-record");
        return false;
    }
    if (!finite_num(r.measured_error) || !finite_num(r.weight)) {
        set_reason(reason, "NODATA:non-finite");
        return false;
    }
    if (r.measured_error < 0.0 || r.measured_error > 1.0 ||
        r.encoded_bytes == 0 || !(r.weight > 0.0)) {
        set_reason(reason, "NODATA:malformed-record");
        return false;
    }
    if (r.action == KvPolicyActionId::Lossless &&
        (r.measured_error > 1e-12 || r.encoded_bytes != r.features.block_bytes)) {
        set_reason(reason, "NODATA:malformed-record");
        return false;
    }
    return true;
}

bool kv_policy_train_config_valid(const KvPolicyTrainConfig & c,
                                  std::string * reason) noexcept {
    if (!finite_num(c.holdout_fraction) || c.holdout_fraction < 0.10 ||
        c.holdout_fraction > 0.50 ||
        !finite_num(c.ridge_lambda) || c.ridge_lambda < 0.0 || c.ridge_lambda > 1.0 ||
        !finite_num(c.classifier_learning_rate) || c.classifier_learning_rate <= 0.0 ||
        c.classifier_learning_rate > 1.0 ||
        !finite_num(c.classifier_l2) || c.classifier_l2 < 0.0 || c.classifier_l2 > 1.0 ||
        !finite_num(c.calibration_safety) || c.calibration_safety < 1.0 ||
        c.calibration_safety > 2.0 ||
        !finite_num(c.error_margin) || c.error_margin < 0.0 || c.error_margin > 0.1 ||
        !finite_num(c.ood_z_threshold) || c.ood_z_threshold < 1.0 ||
        c.ood_z_threshold > 50.0 ||
        c.min_records < 2 || c.min_records_per_action < 2 ||
        c.max_records < c.min_records || c.max_records > 100000 ||
        c.classifier_iterations < 1 || c.classifier_iterations > 5000) {
        set_reason(reason, "NODATA:invalid-config");
        return false;
    }
    return true;
}

bool kv_policy_decision_config_valid(const KvPolicyDecisionConfig & c,
                                     std::string * reason) noexcept {
    if (!finite_num(c.error_budget) || c.error_budget < 0.0 || c.error_budget > 1.0 ||
        !finite_num(c.min_confidence) || c.min_confidence < 0.0 || c.min_confidence > 1.0 ||
        !finite_num(c.error_weight) || c.error_weight < 0.0 || c.error_weight > 100.0) {
        set_reason(reason, "NODATA:invalid-budget");
        return false;
    }
    return true;
}

bool kv_policy_sample_valid(const KvPolicySample & s,
                            std::string * reason) noexcept {
    if (!kv_policy_features_valid(s.features, reason)) return false;
    for (size_t c = 0; c < kKvPolicyActionCount; ++c) {
        if (!finite_num(s.measured_error[c])) {
            set_reason(reason, "NODATA:non-finite");
            return false;
        }
    }
    for (size_t c = 0; c < kKvPolicyActionCount; ++c) {
        if (s.measured_error[c] < 0.0 || s.measured_error[c] > 1.0 ||
            s.measured_bytes[c] == 0) {
            set_reason(reason, "NODATA:malformed-record");
            return false;
        }
    }
    return true;
}

bool kv_policy_model_valid(const KvPolicyModel & m, std::string * reason) noexcept {
    if (m.schema_version != kKvPolicySchemaVersion ||
        m.feature_dim != kKvPolicyFeatureCount ||
        m.action_count != kKvPolicyActionCount ||
        m.basis_dim != kKvPolicyBasisDim) {
        set_reason(reason, "RED:invalid-model");
        return false;
    }
    if (!finite_num(m.holdout_fraction) || m.holdout_fraction < 0.10 ||
        m.holdout_fraction > 0.50 ||
        !finite_num(m.calibration_safety) || m.calibration_safety < 1.0 ||
        m.calibration_safety > 2.0 ||
        !finite_num(m.error_margin) || m.error_margin < 0.0 || m.error_margin > 0.1 ||
        !finite_num(m.ood_z_threshold) || m.ood_z_threshold < 1.0 ||
        m.ood_z_threshold > 50.0 ||
        !finite_num(m.classifier_temperature) || m.classifier_temperature <= 0.0 ||
        m.classifier_temperature > 10.0) {
        set_reason(reason, "RED:invalid-model");
        return false;
    }
    for (size_t j = 0; j < kKvPolicyFeatureCount; ++j) {
        if (!finite_num(m.norm_mean[j]) || !finite_num(m.norm_std[j]) ||
            !(m.norm_std[j] > 0.0)) {
            set_reason(reason, "RED:invalid-model");
            return false;
        }
    }
    const size_t expected = kKvPolicyActionCount * kKvPolicyBasisDim;
    if (m.reg_error.size() != expected || m.reg_bytes.size() != expected ||
        m.clf_weights.size() != expected) {
        set_reason(reason, "RED:invalid-model");
        return false;
    }
    for (size_t i = 0; i < expected; ++i) {
        if (!finite_num(m.reg_error[i]) || !finite_num(m.reg_bytes[i]) ||
            !finite_num(m.clf_weights[i])) {
            set_reason(reason, "RED:invalid-model");
            return false;
        }
    }
    bool any_observed = false;
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        if (m.observed[a] > 1) {
            set_reason(reason, "RED:invalid-model");
            return false;
        }
        if (!finite_num(m.error_scale[a]) || !(m.error_scale[a] > 0.0)) {
            set_reason(reason, "RED:invalid-model");
            return false;
        }
        if (m.observed[a] == 1) any_observed = true;
        const auto & c = m.calibration[a];
        if (!finite_num(c.error_scale) || !(c.error_scale > 0.0) ||
            !finite_num(c.error_mae) || !finite_num(c.error_rmse) ||
            !finite_num(c.bytes_ratio_mae) || c.error_mae < 0.0 ||
            c.error_rmse < 0.0 || c.bytes_ratio_mae < 0.0) {
            set_reason(reason, "RED:invalid-model");
            return false;
        }
    }
    if (!any_observed) {
        set_reason(reason, "RED:invalid-model");
        return false;
    }
    const auto & cm = m.clf_metrics;
    if (!finite_num(cm.accuracy) || !finite_num(cm.balanced_accuracy) ||
        !finite_num(cm.macro_precision) || !finite_num(cm.macro_recall) ||
        !finite_num(cm.macro_f1) || !finite_num(cm.log_loss) ||
        !finite_num(cm.ece) || !finite_num(cm.mean_confidence) ||
        !finite_num(cm.temperature) || cm.temperature <= 0.0 ||
        cm.accuracy < 0.0 || cm.accuracy > 1.0 ||
        cm.ece < 0.0 || cm.ece > 1.0 || cm.log_loss < 0.0) {
        set_reason(reason, "RED:invalid-model");
        return false;
    }
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        if (!finite_num(cm.recall[a]) || cm.recall[a] < 0.0 || cm.recall[a] > 1.0 ||
            !finite_num(cm.class_weight[a]) || cm.class_weight[a] < 0.0) {
            set_reason(reason, "RED:invalid-model");
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Serialization
// -----------------------------------------------------------------------------

std::string kv_policy_model_sha256(const KvPolicyModel & model) {
    return sha256_hex(build_model_body(model));
}

KvPolicyStatus kv_policy_serialize_model(const KvPolicyModel & model,
                                         std::string & envelope,
                                         std::string * reason) {
    envelope.clear();
    if (!kv_policy_model_valid(model, reason)) {
        set_reason(reason, "RED:invalid-model");
        return KvPolicyStatus::RedInvalidModel;
    }
    const std::string body = build_model_body(model);
    if (body.size() > kModelMaxEnvelopeBytes) {
        set_reason(reason, "RED:model-too-large");
        return KvPolicyStatus::RedModelTooLarge;
    }
    const std::string checksum = fnv1a64_hex(body);
    const std::string sha = sha256_hex(body);
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "CYBER_KV_POLICY_MODEL " << kKvPolicySchemaVersion << '\n'
        << "body_len " << body.size() << '\n'
        << "checksum " << checksum << '\n'
        << "sha256 " << sha << '\n'
        << body;
    envelope = oss.str();
    if (envelope.size() > kModelMaxEnvelopeBytes) {
        envelope.clear();
        set_reason(reason, "RED:model-too-large");
        return KvPolicyStatus::RedModelTooLarge;
    }
    return KvPolicyStatus::Ok;
}

KvPolicyStatus kv_policy_deserialize_model(const std::string & envelope,
                                           KvPolicyModel & model,
                                           std::string * reason) {
    if (envelope.empty()) {
        set_reason(reason, "NODATA:empty-model");
        return KvPolicyStatus::NoDataEmptyModel;
    }
    size_t pos = 0;
    std::string l1, l2, l3, l4;
    if (!extract_line(envelope, pos, l1) ||
        !extract_line(envelope, pos, l2) ||
        !extract_line(envelope, pos, l3) ||
        !extract_line(envelope, pos, l4)) {
        set_reason(reason, "RED:malformed-envelope");
        return KvPolicyStatus::RedMalformedEnvelope;
    }
    const auto t1 = split_ws(l1);
    if (t1.size() != 2 || t1[0] != "CYBER_KV_POLICY_MODEL") {
        set_reason(reason, "RED:malformed-envelope");
        return KvPolicyStatus::RedMalformedEnvelope;
    }
    uint32_t version = 0;
    if (!parse_uint32_token(t1[1], version)) {
        set_reason(reason, "RED:malformed-envelope");
        return KvPolicyStatus::RedMalformedEnvelope;
    }
    if (version != kKvPolicySchemaVersion) {
        set_reason(reason, "RED:unsupported-version");
        return KvPolicyStatus::RedUnsupportedVersion;
    }
    const auto t2 = split_ws(l2);
    const auto t3 = split_ws(l3);
    const auto t4 = split_ws(l4);
    uint64_t body_len = 0;
    if (t2.size() != 2 || t2[0] != "body_len" || !parse_u64_token(t2[1], body_len) ||
        t3.size() != 2 || t3[0] != "checksum" || !hex_lower(t3[1], 16) ||
        t4.size() != 2 || t4[0] != "sha256" || !hex_lower(t4[1], 64)) {
        set_reason(reason, "RED:malformed-envelope");
        return KvPolicyStatus::RedMalformedEnvelope;
    }
    if (body_len > kModelMaxEnvelopeBytes) {
        set_reason(reason, "RED:model-too-large");
        return KvPolicyStatus::RedModelTooLarge;
    }
    const std::string body = envelope.substr(pos);
    if (body.size() != body_len) {
        set_reason(reason, "RED:malformed-envelope");
        return KvPolicyStatus::RedMalformedEnvelope;
    }
    if (fnv1a64_hex(body) != t3[1]) {
        set_reason(reason, "RED:checksum-mismatch");
        return KvPolicyStatus::RedChecksumMismatch;
    }
    if (sha256_hex(body) != t4[1]) {
        set_reason(reason, "RED:sha-mismatch");
        return KvPolicyStatus::RedShaMismatch;
    }
    KvPolicyModel parsed;
    std::string parse_reason;
    const KvPolicyStatus st = parse_model_body(body, parsed, &parse_reason);
    if (st != KvPolicyStatus::Ok) {
        if (st == KvPolicyStatus::RedUnsupportedVersion) {
            set_reason(reason, "RED:unsupported-version");
            return KvPolicyStatus::RedUnsupportedVersion;
        }
        if (st == KvPolicyStatus::RedInvalidModel) {
            set_reason(reason, "RED:invalid-model");
            return KvPolicyStatus::RedInvalidModel;
        }
        set_reason(reason, "NODATA:malformed-model");
        return KvPolicyStatus::NoDataMalformedModel;
    }
    if (!kv_policy_model_valid(parsed, &parse_reason)) {
        set_reason(reason, "RED:invalid-model");
        return KvPolicyStatus::RedInvalidModel;
    }
    model = std::move(parsed);
    return KvPolicyStatus::Ok;
}

KvPolicyStatus kv_policy_verify_envelope(const std::string & envelope,
                                         std::string * digest,
                                         std::string * reason) {
    if (digest) digest->clear();
    KvPolicyModel tmp;
    std::string local_reason;
    const KvPolicyStatus st = kv_policy_deserialize_model(envelope, tmp, &local_reason);
    if (st != KvPolicyStatus::Ok) {
        if (reason) *reason = local_reason;
        return st;
    }
    if (digest) *digest = kv_policy_model_sha256(tmp);
    return KvPolicyStatus::Ok;
}

// -----------------------------------------------------------------------------
// Training
// -----------------------------------------------------------------------------

namespace {

KvPolicyStatus train_model(const std::vector<KvPolicyRecord> & records,
                           const KvPolicyTrainConfig & config,
                           KvPolicyModel & out,
                           std::string * reason) {
    std::string cfg_reason;
    if (!kv_policy_train_config_valid(config, &cfg_reason)) {
        set_reason(reason, "NODATA:invalid-config");
        return KvPolicyStatus::NoDataInvalidConfig;
    }
    if (records.size() > config.max_records) {
        set_reason(reason, "RED:too-many-records");
        return KvPolicyStatus::RedTooManyRecords;
    }
    if (records.size() < config.min_records) {
        set_reason(reason, "NODATA:insufficient-records");
        return KvPolicyStatus::NoDataInsufficient;
    }
    for (const auto & rec : records) {
        std::string rr;
        if (!kv_policy_record_valid(rec, &rr)) {
            if (rr.rfind("NODATA:non-finite", 0) == 0) {
                set_reason(reason, "NODATA:non-finite");
                return KvPolicyStatus::NoDataNonFinite;
            }
            set_reason(reason, "NODATA:malformed-record");
            return KvPolicyStatus::NoDataMalformedRecord;
        }
    }

    std::array<size_t, kKvPolicyActionCount> present_counts{};
    for (const auto & rec : records) {
        present_counts[static_cast<size_t>(rec.action)] += 1;
    }
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        if (present_counts[a] > 0 &&
            present_counts[a] < config.min_records_per_action) {
            set_reason(reason, "NODATA:insufficient-class-samples");
            return KvPolicyStatus::NoDataClassSamples;
        }
    }

    // Deterministic stratified split: every action's occurrences are assigned
    // by residue modulo a period derived from holdout_fraction; all actions
    // share the seeded residue so the split is not biased toward one label.
    const size_t period = std::max<size_t>(
            2, static_cast<size_t>(std::llround(1.0 / config.holdout_fraction)));
    const size_t offset = static_cast<size_t>(config.split_seed % period);
    std::vector<size_t> train_idx;
    std::vector<size_t> holdout_idx;
    std::array<size_t, kKvPolicyActionCount> seen{};
    for (size_t i = 0; i < records.size(); ++i) {
        const size_t a = static_cast<size_t>(records[i].action);
        const size_t occ = seen[a]++;
        if ((occ % period) == offset) {
            holdout_idx.push_back(i);
        } else {
            train_idx.push_back(i);
        }
    }

    std::array<uint32_t, kKvPolicyActionCount> counts_train{};
    std::array<uint32_t, kKvPolicyActionCount> counts_holdout{};
    for (size_t i : train_idx) ++counts_train[static_cast<size_t>(records[i].action)];
    for (size_t i : holdout_idx) ++counts_holdout[static_cast<size_t>(records[i].action)];
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        if (present_counts[a] > 0 &&
            (counts_train[a] == 0 || counts_holdout[a] == 0)) {
            set_reason(reason, "NODATA:insufficient-holdout");
            return KvPolicyStatus::NoDataHoldout;
        }
    }
    if (train_idx.empty() || holdout_idx.empty()) {
        set_reason(reason, "NODATA:insufficient-holdout");
        return KvPolicyStatus::NoDataHoldout;
    }

    out = KvPolicyModel();
    out.holdout_fraction = config.holdout_fraction;
    out.calibration_safety = config.calibration_safety;
    out.error_margin = config.error_margin;
    out.ood_z_threshold = config.ood_z_threshold;
    out.class_weight_balanced = config.class_weight_balanced;
    out.train_counts = counts_train;
    out.holdout_counts = counts_holdout;

    const size_t n = records.size();
    std::vector<std::array<double, kKvPolicyFeatureCount>> raw(n);
    for (size_t i = 0; i < n; ++i) raw[i] = raw_feature_values(records[i].features);

    for (size_t j = 0; j < kKvPolicyFeatureCount; ++j) {
        double mean = 0.0;
        for (size_t i : train_idx) mean += raw[i][j];
        mean /= static_cast<double>(train_idx.size());
        double var = 0.0;
        for (size_t i : train_idx) {
            const double d = raw[i][j] - mean;
            var += d * d;
        }
        var /= static_cast<double>(train_idx.size());
        double sd = std::sqrt(std::max(0.0, var));
        if (!finite_num(sd) || sd < kMinStd) sd = 1.0;
        out.norm_mean[j] = mean;
        out.norm_std[j] = sd;
    }

    std::vector<std::array<double, kKvPolicyBasisDim>> bases(n);
    for (size_t i = 0; i < n; ++i) {
        bases[i] = make_basis(standardize_features(records[i].features,
                                                   out.norm_mean, out.norm_std));
    }

    out.reg_error.assign(kKvPolicyActionCount * kKvPolicyBasisDim, 0.0);
    out.reg_bytes.assign(kKvPolicyActionCount * kKvPolicyBasisDim, 0.0);
    out.observed.fill(0);
    out.error_scale.fill(1.0);

    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        if (present_counts[a] == 0) continue;
        out.observed[a] = 1;
        std::vector<size_t> idx_a;
        idx_a.reserve(counts_train[a]);
        for (size_t i : train_idx) {
            if (static_cast<size_t>(records[i].action) == a) idx_a.push_back(i);
        }
        std::vector<double> target_err(n, 0.0);
        std::vector<double> target_ratio(n, 0.0);
        for (size_t i : idx_a) {
            target_err[i] = records[i].measured_error;
            target_ratio[i] = static_cast<double>(records[i].encoded_bytes) /
                              static_cast<double>(records[i].features.block_bytes);
        }
        std::vector<double> werr, wbytes;
        if (!fit_ridge(idx_a, records, bases, target_err, config.ridge_lambda, werr) ||
            !fit_ridge(idx_a, records, bases, target_ratio, config.ridge_lambda, wbytes)) {
            set_reason(reason, "NODATA:insufficient-records");
            return KvPolicyStatus::NoDataInsufficient;
        }
        for (size_t d = 0; d < kKvPolicyBasisDim; ++d) {
            out.reg_error[a * kKvPolicyBasisDim + d] = werr[d];
            out.reg_bytes[a * kKvPolicyBasisDim + d] = wbytes[d];
        }
    }

    // Multinomial logistic classifier with optional balanced class weights.
    std::array<double, kKvPolicyActionCount> cw{};
    cw.fill(1.0);
    size_t present_actions = 0;
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        if (present_counts[a] > 0) ++present_actions;
    }
    if (config.class_weight_balanced) {
        const double total = static_cast<double>(train_idx.size());
        for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
            if (counts_train[a] > 0 && present_actions > 0) {
                cw[a] = total /
                        (static_cast<double>(present_actions) *
                         static_cast<double>(counts_train[a]));
            } else {
                cw[a] = 0.0;
            }
        }
    }

    std::vector<double> W(kKvPolicyActionCount * kKvPolicyBasisDim, 0.0);
    double total_sw = 0.0;
    for (size_t i : train_idx) {
        const size_t y = static_cast<size_t>(records[i].action);
        total_sw += records[i].weight * cw[y];
    }
    if (!(total_sw > 0.0)) {
        set_reason(reason, "NODATA:insufficient-records");
        return KvPolicyStatus::NoDataInsufficient;
    }

    std::vector<double> grad(kKvPolicyActionCount * kKvPolicyBasisDim, 0.0);
    for (uint32_t iter = 0; iter < config.classifier_iterations; ++iter) {
        grad.assign(kKvPolicyActionCount * kKvPolicyBasisDim, 0.0);
        for (size_t i : train_idx) {
            const size_t y = static_cast<size_t>(records[i].action);
            const auto p = train_probabilities(W, bases[i]);
            const double sw = records[i].weight * cw[y] / total_sw;
            if (!(sw > 0.0)) continue;
            for (size_t c = 0; c < kKvPolicyActionCount; ++c) {
                const double coeff = (p[c] - (c == y ? 1.0 : 0.0)) * sw;
                if (coeff == 0.0) continue;
                for (size_t d = 0; d < kKvPolicyBasisDim; ++d) {
                    grad[c * kKvPolicyBasisDim + d] += coeff * bases[i][d];
                }
            }
        }
        for (size_t c = 0; c < kKvPolicyActionCount; ++c) {
            for (size_t d = 0; d < kKvPolicyBasisDim; ++d) {
                const size_t idx = c * kKvPolicyBasisDim + d;
                double g = grad[idx];
                if (d > 0) g += config.classifier_l2 * W[idx];
                W[idx] -= config.classifier_learning_rate * g;
            }
        }
    }
    out.clf_weights = W;

    // Holdout temperature scaling on a deterministic grid.
    double best_t = 1.0;
    double best_nll = std::numeric_limits<double>::infinity();
    for (uint32_t k = 0; k <= 30; ++k) {
        const double t = 0.5 + 0.05 * static_cast<double>(k);
        const double nll = nll_holdout(out, holdout_idx, records, bases, t);
        if (nll < best_nll - 1e-12) {
            best_nll = nll;
            best_t = t;
        }
    }
    out.classifier_temperature = best_t;
    out.clf_metrics = compute_classification_metrics(
            out, holdout_idx, records, bases, best_t);
    out.clf_metrics.class_weight = cw;

    // Per-action holdout calibration of the error regressor: conservative
    // multiplicative safety scaled by the worst observed under-prediction.
    for (size_t a = 0; a < kKvPolicyActionCount; ++a) {
        KvPolicyActionCalibration cal;
        cal.observed = (present_counts[a] > 0);
        cal.train_records = counts_train[a];
        cal.holdout_records = counts_holdout[a];
        if (cal.observed && cal.holdout_records > 0) {
            double max_ratio = 0.0;
            double abs_err = 0.0, sq_err = 0.0, ratio_err = 0.0;
            size_t cnt = 0;
            for (size_t i : holdout_idx) {
                if (static_cast<size_t>(records[i].action) != a) continue;
                const double pred_err = clamp01(dot_vec(
                        &out.reg_error[a * kKvPolicyBasisDim], bases[i]));
                const double pred_ratio = clamp_finite(dot_vec(
                        &out.reg_bytes[a * kKvPolicyBasisDim], bases[i]), 0.0, 2.0);
                const double actual_err = records[i].measured_error;
                const double actual_ratio =
                        static_cast<double>(records[i].encoded_bytes) /
                        static_cast<double>(records[i].features.block_bytes);
                max_ratio = std::max(max_ratio, actual_err / std::max(pred_err, 1e-4));
                const double d = std::fabs(actual_err - pred_err);
                abs_err += d;
                sq_err += d * d;
                ratio_err += std::fabs(actual_ratio - pred_ratio);
                ++cnt;
            }
            if (cnt > 0) {
                const double inv = 1.0 / static_cast<double>(cnt);
                cal.error_mae = abs_err * inv;
                cal.error_rmse = std::sqrt(sq_err * inv);
                cal.bytes_ratio_mae = ratio_err * inv;
            }
            if (a == static_cast<size_t>(KvPolicyActionId::Lossless)) {
                cal.error_scale = 1.0;
            } else {
                cal.error_scale = std::max(
                        1.0, max_ratio * config.calibration_safety);
            }
        }
        out.error_scale[a] = cal.error_scale;
        out.calibration[a] = cal;
    }

    std::string vr;
    if (!kv_policy_model_valid(out, &vr)) {
        set_reason(reason, "RED:invalid-model");
        return KvPolicyStatus::RedInvalidModel;
    }
    return KvPolicyStatus::Ok;
}

} // namespace

KvPolicyClassifier::KvPolicyClassifier() = default;

KvPolicyStatus KvPolicyClassifier::train(const std::vector<KvPolicyRecord> & records,
                                         const KvPolicyTrainConfig & config) {
    valid_ = false;
    model_ = KvPolicyModel();
    model_sha256_.clear();
    KvPolicyModel trained;
    std::string reason;
    const KvPolicyStatus st = train_model(records, config, trained, &reason);
    if (st != KvPolicyStatus::Ok) return st;
    model_ = std::move(trained);
    model_sha256_ = kv_policy_model_sha256(model_);
    valid_ = true;
    return KvPolicyStatus::Ok;
}

KvPolicyStatus KvPolicyClassifier::load_model(const KvPolicyModel & model,
                                              std::string * reason) {
    valid_ = false;
    model_ = KvPolicyModel();
    model_sha256_.clear();
    if (!kv_policy_model_valid(model, reason)) {
        set_reason(reason, "RED:invalid-model");
        return KvPolicyStatus::RedInvalidModel;
    }
    model_ = model;
    model_sha256_ = kv_policy_model_sha256(model_);
    valid_ = true;
    return KvPolicyStatus::Ok;
}

KvPolicyStatus KvPolicyClassifier::load_serialized(const std::string & envelope,
                                                   std::string * reason) {
    valid_ = false;
    model_ = KvPolicyModel();
    model_sha256_.clear();
    KvPolicyModel parsed;
    std::string local;
    const KvPolicyStatus st = kv_policy_deserialize_model(envelope, parsed, &local);
    if (st != KvPolicyStatus::Ok) {
        if (reason) *reason = local;
        return st;
    }
    model_ = std::move(parsed);
    model_sha256_ = kv_policy_model_sha256(model_);
    valid_ = true;
    return KvPolicyStatus::Ok;
}

KvPolicyStatus KvPolicyClassifier::serialize(std::string & envelope,
                                             std::string * reason) const {
    if (!valid_) {
        envelope.clear();
        set_reason(reason, "RED:invalid-model");
        return KvPolicyStatus::RedInvalidModel;
    }
    return kv_policy_serialize_model(model_, envelope, reason);
}

// -----------------------------------------------------------------------------
// Classification / decision
// -----------------------------------------------------------------------------

KvPolicyClassification KvPolicyClassifier::classify(
        const KvPolicyFeatures & features) const {
    KvPolicyClassification out;
    if (!valid_) {
        out.status = KvPolicyStatus::RedInvalidModel;
        out.reason = kv_policy_status_reason(out.status);
        return out;
    }
    std::string fr;
    if (!kv_policy_features_valid(features, &fr)) {
        out.status = KvPolicyStatus::NoDataInvalidFeature;
        out.reason = "NODATA:invalid-feature";
        if (fr.rfind("NODATA:non-finite", 0) == 0) {
            out.status = KvPolicyStatus::NoDataNonFinite;
            out.reason = "NODATA:non-finite";
        }
        return out;
    }
    const auto z = standardize_features(features, model_.norm_mean, model_.norm_std);
    const auto b = make_basis(z);
    out.max_abs_z = max_abs_z(z);
    out.ood = (out.max_abs_z > model_.ood_z_threshold);
    out.probabilities = model_probabilities(model_, b, model_.classifier_temperature);
    if (out.ood) {
        out.status = KvPolicyStatus::Ok;
        out.reason = "OK:ood";
        out.predicted_action = KvPolicyActionId::Lossless;
        out.confidence = 0.0;
        return out;
    }
    size_t arg = 0;
    for (size_t c = 1; c < kKvPolicyActionCount; ++c) {
        if (out.probabilities[c] > out.probabilities[arg]) arg = c;
    }
    out.predicted_action = static_cast<KvPolicyActionId>(arg);
    out.confidence = out.probabilities[arg];
    out.status = KvPolicyStatus::Ok;
    out.reason = "OK";
    return out;
}

KvPolicyDecision KvPolicyClassifier::decide(
        const KvPolicyFeatures & features,
        const KvPolicyDecisionConfig & config) const {
    if (!valid_) {
        return failed_decision(KvPolicyStatus::RedInvalidModel, nullptr, "");
    }
    if (!kv_policy_decision_config_valid(config, nullptr)) {
        return failed_decision(KvPolicyStatus::NoDataInvalidBudget, &model_, model_sha256_);
    }
    std::string fr;
    if (!kv_policy_features_valid(features, &fr)) {
        const KvPolicyStatus st = (fr.rfind("NODATA:non-finite", 0) == 0)
                                          ? KvPolicyStatus::NoDataNonFinite
                                          : KvPolicyStatus::NoDataInvalidFeature;
        return failed_decision(st, &model_, model_sha256_);
    }

    const auto z = standardize_features(features, model_.norm_mean, model_.norm_std);
    const auto b = make_basis(z);
    const double mz = max_abs_z(z);
    const bool ood = (mz > model_.ood_z_threshold);

    KvPolicyDecision d;
    d.error_budget = config.error_budget;
    d.max_abs_z = mz;
    d.ood = ood;
    d.model_sha256 = model_sha256_;
    d.action = KvPolicyActionId::Lossless;
    d.predicted_error = 0.0;
    d.predicted_bytes = features.block_bytes;
    d.allowed = true;

    if (ood) {
        d.status = KvPolicyStatus::FallbackOod;
        d.reason = kv_policy_status_reason(d.status);
        d.used_fallback = true;
        d.confidence = 0.0;
        d.selected_probability = 0.0;
        finalize_decision(d);
        return d;
    }

    const auto probs = model_probabilities(model_, b, model_.classifier_temperature);
    size_t pmax_idx = 0;
    double pmax = probs[0];
    for (size_t c = 1; c < kKvPolicyActionCount; ++c) {
        if (probs[c] > pmax) {
            pmax = probs[c];
            pmax_idx = c;
        }
    }
    d.confidence = pmax;
    d.selected_probability = probs[0];

    if (config.min_confidence > 0.0 && pmax < config.min_confidence) {
        d.status = KvPolicyStatus::FallbackLowConfidence;
        d.reason = kv_policy_status_reason(d.status);
        d.used_fallback = true;
        finalize_decision(d);
        return d;
    }
    if (config.error_budget <= 0.0) {
        d.status = KvPolicyStatus::FallbackLossless;
        d.reason = kv_policy_status_reason(d.status);
        d.used_fallback = true;
        finalize_decision(d);
        return d;
    }

    bool found = false;
    size_t best = 0;
    double best_err = 0.0;
    uint64_t best_bytes = 0;
    for (size_t a = 1; a < kKvPolicyActionCount; ++a) {
        if (model_.observed[a] == 0) continue;
        const double raw_err = clamp01(
                dot_vec(&model_.reg_error[a * kKvPolicyBasisDim], b));
        const double cal_err = clamp01(
                raw_err * model_.error_scale[a] + model_.error_margin);
        if (cal_err > config.error_budget + 1e-12) continue;
        const double ratio = clamp_finite(
                dot_vec(&model_.reg_bytes[a * kKvPolicyBasisDim], b), 0.0, 2.0);
        double bd = ratio * static_cast<double>(features.block_bytes);
        if (!finite_num(bd) || bd > static_cast<double>(features.block_bytes)) {
            bd = static_cast<double>(features.block_bytes);
        }
        uint64_t pred_bytes = 1;
        if (bd >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
            pred_bytes = std::numeric_limits<uint64_t>::max();
        } else if (bd > 1.0) {
            pred_bytes = static_cast<uint64_t>(bd + 0.5);
        }
        const double score =
                static_cast<double>(pred_bytes) +
                config.error_weight * cal_err * static_cast<double>(features.block_bytes);
        const double best_score =
                static_cast<double>(best_bytes) +
                config.error_weight * best_err * static_cast<double>(features.block_bytes);
        if (!found || score < best_score ||
            (score == best_score &&
             (pred_bytes < best_bytes ||
              (pred_bytes == best_bytes &&
               (cal_err < best_err ||
                (cal_err == best_err && a < best)))))) {
            found = true;
            best = a;
            best_err = cal_err;
            best_bytes = pred_bytes;
        }
    }

    if (!found) {
        d.status = KvPolicyStatus::FallbackNoFeasible;
        d.reason = kv_policy_status_reason(d.status);
        d.used_fallback = true;
        d.action = KvPolicyActionId::Lossless;
        d.predicted_error = 0.0;
        d.predicted_bytes = features.block_bytes;
        d.selected_probability = probs[0];
        (void)pmax_idx;
        finalize_decision(d);
        return d;
    }

    d.status = KvPolicyStatus::Ok;
    d.reason = "OK";
    d.allowed = true;
    d.used_fallback = false;
    d.action = static_cast<KvPolicyActionId>(best);
    d.predicted_error = best_err;
    d.predicted_bytes = best_bytes;
    d.selected_probability = probs[best];
    finalize_decision(d);
    return d;
}

std::string kv_policy_decision_receipt_json(const KvPolicyDecision & d) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{"
        << "\"schema\":\"cyber_kv_policy_decision_v1\""
        << ",\"scope\":\"SYNTHETIC-MODEL\""
        << ",\"execution_class\":\"classical-cpu\""
        << ",\"status\":" << static_cast<int32_t>(d.status)
        << ",\"reason\":\"" << json_escape(d.reason) << "\""
        << ",\"allowed\":" << (d.allowed ? "true" : "false")
        << ",\"used_fallback\":" << (d.used_fallback ? "true" : "false")
        << ",\"ood\":" << (d.ood ? "true" : "false")
        << ",\"action\":" << static_cast<unsigned>(d.action)
        << ",\"action_name\":\"" << json_escape(kv_policy_action_name(d.action)) << "\""
        << ",\"action_config\":\"" << json_escape(kv_policy_action_config(d.action)) << "\""
        << ",\"error_budget\":" << json_double(d.error_budget)
        << ",\"predicted_error\":" << json_double(d.predicted_error)
        << ",\"predicted_bytes\":" << d.predicted_bytes
        << ",\"confidence\":" << json_double(d.confidence)
        << ",\"selected_probability\":" << json_double(d.selected_probability)
        << ",\"max_abs_z\":" << json_double(d.max_abs_z)
        << ",\"model_sha256\":\"" << json_escape(d.model_sha256) << "\""
        << "}";
    return oss.str();
}

// -----------------------------------------------------------------------------
// Evaluation and controls
// -----------------------------------------------------------------------------

namespace {

KvPolicyEvalResult finalize_eval(KvPolicyEvalMetrics m,
                                 double error_sum,
                                 double bytes_sum,
                                 uint64_t raw_sum,
                                 uint64_t enc_sum) {
    KvPolicyEvalResult r;
    r.status = KvPolicyStatus::Ok;
    r.reason = "OK";
    if (m.samples > 0) {
        const double n = static_cast<double>(m.samples);
        m.avg_error = error_sum / n;
        m.avg_compressed_bytes = bytes_sum / n;
        m.avg_confidence /= n;
    }
    m.avg_compression_ratio =
            (enc_sum > 0) ? static_cast<double>(raw_sum) / static_cast<double>(enc_sum)
                          : 0.0;
    r.metrics = m;
    return r;
}

KvPolicyEvalResult eval_error(KvPolicyStatus st, const std::string & reason) {
    KvPolicyEvalResult r;
    r.status = st;
    r.reason = reason;
    return r;
}

} // namespace

KvPolicyEvalResult kv_policy_evaluate_learned(
        const KvPolicyClassifier & classifier,
        const std::vector<KvPolicySample> & samples,
        const KvPolicyDecisionConfig & config) {
    std::string reason;
    const KvPolicyStatus st = validate_eval_inputs(samples, config.error_budget, &reason);
    if (st != KvPolicyStatus::Ok) return eval_error(st, reason);
    if (!kv_policy_decision_config_valid(config, &reason)) {
        return eval_error(KvPolicyStatus::NoDataInvalidBudget, "NODATA:invalid-budget");
    }
    if (!classifier.valid()) {
        return eval_error(KvPolicyStatus::RedInvalidModel, "RED:invalid-model");
    }
    KvPolicyEvalMetrics m;
    m.budget = config.error_budget;
    double error_sum = 0.0, bytes_sum = 0.0;
    uint64_t raw_sum = 0, enc_sum = 0;
    for (const auto & s : samples) {
        const KvPolicyDecision d = classifier.decide(s.features, config);
        if (!kv_policy_status_usable(d.status)) {
            return eval_error(d.status, d.reason);
        }
        accumulate_eval(s, d.action, d.used_fallback, d.confidence,
                        config.error_budget, m, error_sum, bytes_sum, raw_sum, enc_sum);
    }
    return finalize_eval(m, error_sum, bytes_sum, raw_sum, enc_sum);
}

KvPolicyEvalResult kv_policy_evaluate_oracle(
        const std::vector<KvPolicySample> & samples,
        double error_budget) {
    std::string reason;
    const KvPolicyStatus st = validate_eval_inputs(samples, error_budget, &reason);
    if (st != KvPolicyStatus::Ok) return eval_error(st, reason);
    KvPolicyEvalMetrics m;
    m.budget = error_budget;
    double error_sum = 0.0, bytes_sum = 0.0;
    uint64_t raw_sum = 0, enc_sum = 0;
    for (const auto & s : samples) {
        size_t best = 0;
        uint64_t best_bytes = s.measured_bytes[0];
        double best_err = s.measured_error[0];
        for (size_t a = 1; a < kKvPolicyActionCount; ++a) {
            if (s.measured_error[a] > error_budget + 1e-12) continue;
            if (s.measured_bytes[a] < best_bytes ||
                (s.measured_bytes[a] == best_bytes &&
                 (s.measured_error[a] < best_err ||
                  (s.measured_error[a] == best_err && a < best)))) {
                best = a;
                best_bytes = s.measured_bytes[a];
                best_err = s.measured_error[a];
            }
        }
        accumulate_eval(s, static_cast<KvPolicyActionId>(best), false, 1.0,
                        error_budget, m, error_sum, bytes_sum, raw_sum, enc_sum);
    }
    return finalize_eval(m, error_sum, bytes_sum, raw_sum, enc_sum);
}

KvPolicyEvalResult kv_policy_evaluate_fixed(
        const std::vector<KvPolicySample> & samples,
        KvPolicyActionId fixed_action,
        double error_budget) {
    std::string reason;
    const KvPolicyStatus st = validate_eval_inputs(samples, error_budget, &reason);
    if (st != KvPolicyStatus::Ok) return eval_error(st, reason);
    if (!kv_policy_action_valid(fixed_action)) {
        return eval_error(KvPolicyStatus::NoDataMalformedRecord,
                          "NODATA:malformed-record");
    }
    KvPolicyEvalMetrics m;
    m.budget = error_budget;
    double error_sum = 0.0, bytes_sum = 0.0;
    uint64_t raw_sum = 0, enc_sum = 0;
    for (const auto & s : samples) {
        const size_t a = static_cast<size_t>(fixed_action);
        const bool fits = s.measured_error[a] <= error_budget + 1e-12;
        const KvPolicyActionId chosen = fits ? fixed_action : KvPolicyActionId::Lossless;
        accumulate_eval(s, chosen, !fits, 1.0, error_budget, m,
                        error_sum, bytes_sum, raw_sum, enc_sum);
    }
    return finalize_eval(m, error_sum, bytes_sum, raw_sum, enc_sum);
}

KvPolicyEvalResult kv_policy_evaluate_heuristic(
        const std::vector<KvPolicySample> & samples,
        double error_budget) {
    std::string reason;
    const KvPolicyStatus st = validate_eval_inputs(samples, error_budget, &reason);
    if (st != KvPolicyStatus::Ok) return eval_error(st, reason);
    KvPolicyEvalMetrics m;
    m.budget = error_budget;
    double error_sum = 0.0, bytes_sum = 0.0;
    uint64_t raw_sum = 0, enc_sum = 0;
    for (const auto & s : samples) {
        const KvPolicyActionId proposed = heuristic_action(s.features);
        const size_t a = static_cast<size_t>(proposed);
        const bool fits = s.measured_error[a] <= error_budget + 1e-12;
        const KvPolicyActionId chosen = fits ? proposed : KvPolicyActionId::Lossless;
        accumulate_eval(s, chosen, !fits, 1.0, error_budget, m,
                        error_sum, bytes_sum, raw_sum, enc_sum);
    }
    return finalize_eval(m, error_sum, bytes_sum, raw_sum, enc_sum);
}

} // namespace kvpolicy
} // namespace cyber_llama
