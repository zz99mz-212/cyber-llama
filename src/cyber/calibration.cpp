// Clean-room deterministic probability / confidence calibration prototype
// (R172). Classical scalar CPU only. See calibration.hpp for scope.

#include "cyber_llama/calibration.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace calibration {

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "classical deterministic CPU calibration prototype; synthetic "
           "fixtures only; no quantum algorithm or speedup; not a production "
           "call path";
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::NoData: return "NoData";
        case Status::Rejected: return "Rejected";
    }
    return "NoData";
}

std::string status_token(Status status, const std::string & reason) {
    switch (status) {
        case Status::Ok: return "OBSERVED";
        case Status::NoData:
            return reason.empty() ? "NODATA:unspecified" : "NODATA:" + reason;
        case Status::Rejected:
            return reason.empty() ? "RED:unspecified" : "RED:" + reason;
    }
    return "NODATA:unspecified";
}

const char * kind_name(CalibratorKind kind) noexcept {
    switch (kind) {
        case CalibratorKind::Identity: return "identity";
        case CalibratorKind::Temperature: return "temperature";
        case CalibratorKind::Platt: return "platt";
        case CalibratorKind::Isotonic: return "isotonic";
        case CalibratorKind::Classwise: return "classwise";
    }
    return "identity";
}

bool kind_from_name(const std::string & name, CalibratorKind & out) {
    if (name == "identity") { out = CalibratorKind::Identity; return true; }
    if (name == "temperature") { out = CalibratorKind::Temperature; return true; }
    if (name == "platt") { out = CalibratorKind::Platt; return true; }
    if (name == "isotonic") { out = CalibratorKind::Isotonic; return true; }
    if (name == "classwise") { out = CalibratorKind::Classwise; return true; }
    return false;
}

bool finite(double value) noexcept { return std::isfinite(value); }

bool valid_probability(double value) noexcept {
    return std::isfinite(value) && value >= 0.0 && value <= 1.0;
}

namespace {

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

uint32_t rotate_right(uint32_t value, uint32_t amount) {
    return (value >> amount) | (value << (32u - amount));
}

const uint32_t kSha256Round[64] = {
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
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

}  // namespace

std::string sha256_hex(const std::string & text) {
    std::array<uint32_t, 8> state = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                    0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                    0x1f83d9abu, 0x5be0cd19u};
    std::vector<uint8_t> message(text.begin(), text.end());
    const uint64_t bit_length = static_cast<uint64_t>(message.size()) * 8u;
    message.push_back(0x80u);
    while (message.size() % 64u != 56u) {
        message.push_back(0u);
    }
    for (int shift = 7; shift >= 0; --shift) {
        message.push_back(static_cast<uint8_t>((bit_length >> (shift * 8)) & 0xffu));
    }

    for (std::size_t offset = 0; offset < message.size(); offset += 64u) {
        uint32_t w[64];
        for (std::size_t i = 0; i < 16; ++i) {
            const std::size_t at = offset + 4u * i;
            w[i] = (static_cast<uint32_t>(message[at]) << 24) |
                   (static_cast<uint32_t>(message[at + 1]) << 16) |
                   (static_cast<uint32_t>(message[at + 2]) << 8) |
                   static_cast<uint32_t>(message[at + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotate_right(w[i - 15], 7) ^
                                rotate_right(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotate_right(w[i - 2], 17) ^
                                rotate_right(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^
                                rotate_right(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = h + s1 + ch + kSha256Round[i] + w[i];
            const uint32_t s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^
                                rotate_right(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    char buffer[65];
    for (std::size_t i = 0; i < 8; ++i) {
        std::snprintf(buffer + 8u * i, 9u, "%08x",
                      static_cast<unsigned>(state[i]));
    }
    return std::string(buffer, 64u);
}

namespace {

// ---------------------------------------------------------------------------
// Scalar helpers
// ---------------------------------------------------------------------------

double clamp_value(double value, double low, double high) {
    if (value < low) return low;
    if (value > high) return high;
    return value;
}

double sigmoid(double value) {
    if (value >= 0.0) {
        const double e = std::exp(-value);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(value);
    return e / (1.0 + e);
}

double logit_probability(double probability) {
    const double p = clamp_value(probability, kProbabilityEpsilon,
                                 1.0 - kProbabilityEpsilon);
    return std::log(p / (1.0 - p));
}

double binary_nll(double probability, uint8_t correct) {
    const double p = clamp_value(probability, kProbabilityEpsilon,
                                 1.0 - kProbabilityEpsilon);
    return correct != 0u ? -std::log(p) : -std::log1p(-p);
}

template <typename Fn>
double golden_section_min(double low, double high, uint32_t iterations,
                          Fn fn) {
    const double phi = 0.6180339887498949;
    double c = high - phi * (high - low);
    double d = low + phi * (high - low);
    double fc = fn(c);
    double fd = fn(d);
    for (uint32_t i = 0; i < iterations; ++i) {
        if (fc < fd) {
            high = d;
            d = c;
            fd = fc;
            c = high - phi * (high - low);
            fc = fn(c);
        } else {
            low = c;
            c = d;
            fc = fd;
            d = low + phi * (high - low);
            fd = fn(d);
        }
    }
    return 0.5 * (low + high);
}

void fill_reliability(Metrics & metrics,
                      const std::vector<double> & confidence,
                      const std::vector<uint8_t> & correct, uint32_t bins) {
    metrics.bins.assign(bins, ReliabilityBin{});
    for (uint32_t b = 0; b < bins; ++b) {
        metrics.bins[b].lower = static_cast<double>(b) / static_cast<double>(bins);
        metrics.bins[b].upper =
            static_cast<double>(b + 1u) / static_cast<double>(bins);
    }
    std::vector<double> confidence_sum(bins, 0.0);
    std::vector<double> accuracy_sum(bins, 0.0);
    std::vector<std::size_t> counts(bins, 0);
    for (std::size_t i = 0; i < confidence.size(); ++i) {
        std::size_t index =
            static_cast<std::size_t>(confidence[i] * static_cast<double>(bins));
        if (index >= bins) index = bins - 1u;
        confidence_sum[index] += confidence[i];
        accuracy_sum[index] += static_cast<double>(correct[i]);
        ++counts[index];
    }
    const double total = static_cast<double>(confidence.size());
    double ece = 0.0;
    double mce = 0.0;
    for (uint32_t b = 0; b < bins; ++b) {
        if (counts[b] == 0) continue;
        ReliabilityBin & bin = metrics.bins[b];
        bin.count = counts[b];
        bin.mean_confidence = confidence_sum[b] / static_cast<double>(counts[b]);
        bin.accuracy = accuracy_sum[b] / static_cast<double>(counts[b]);
        const double gap = std::fabs(bin.accuracy - bin.mean_confidence);
        ece += (static_cast<double>(counts[b]) / total) * gap;
        if (gap > mce) mce = gap;
    }
    metrics.ece = ece;
    metrics.mce = mce;
}

// ---------------------------------------------------------------------------
// Canonical text encoding
// ---------------------------------------------------------------------------

std::string format_double(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string(buffer);
}

bool parse_double(const std::string & text, double & out) {
    if (text.empty()) return false;
    char * end = nullptr;
    errno = 0;
    const double value = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size()) return false;
    if (errno == ERANGE) return false;
    if (!std::isfinite(value)) return false;
    out = value;
    return true;
}

bool parse_u64(const std::string & text, uint64_t & out) {
    if (text.empty() || text[0] == '-') return false;
    char * end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (end != text.c_str() + text.size()) return false;
    if (errno == ERANGE) return false;
    out = static_cast<uint64_t>(value);
    return true;
}

bool parse_u32(const std::string & text, uint32_t & out) {
    uint64_t value = 0;
    if (!parse_u64(text, value)) return false;
    if (value > 0xffffffffULL) return false;
    out = static_cast<uint32_t>(value);
    return true;
}

std::string join_doubles(const std::vector<double> & values) {
    std::string text;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) text += ',';
        text += format_double(values[i]);
    }
    return text;
}

bool split_doubles(const std::string & text, std::vector<double> & out) {
    out.clear();
    if (text.empty()) return true;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = text.find(',', start);
        const std::string piece = text.substr(
            start, comma == std::string::npos ? std::string::npos : comma - start);
        double value = 0.0;
        if (!parse_double(piece, value)) return false;
        out.push_back(value);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return true;
}

std::string params_payload(const CalibrationParams & params) {
    std::string text;
    text += "cyber-llama-calibration-v1\n";
    text += "kind=";
    text += kind_name(params.kind);
    text += '\n';
    text += "train_samples=" + std::to_string(params.train_samples) + "\n";
    text += "temperature=" + format_double(params.temperature) + "\n";
    text += "platt_a=" + format_double(params.platt_a) + "\n";
    text += "platt_b=" + format_double(params.platt_b) + "\n";
    text += "classes=" + std::to_string(params.classes) + "\n";
    text += "iso_x=" + join_doubles(params.iso_x) + "\n";
    text += "iso_y=" + join_doubles(params.iso_y) + "\n";
    text += "class_weight=" + join_doubles(params.class_weight) + "\n";
    text += "class_bias=" + join_doubles(params.class_bias) + "\n";
    return text;
}

std::string compute_digest(const CalibrationParams & params) {
    return sha256_hex(params_payload(params));
}

bool is_lower_hex(const std::string & text) {
    for (const char c : text) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Fitting helpers
// ---------------------------------------------------------------------------

double temperature_binary_nll(const std::vector<Sample> & samples,
                              double temperature) {
    double total = 0.0;
    for (const Sample & sample : samples) {
        const double p = sigmoid(logit_probability(sample.score) / temperature);
        total += binary_nll(p, sample.correct);
    }
    return total;
}

double fit_temperature_binary(const std::vector<Sample> & samples,
                              double min_temperature, double max_temperature,
                              uint32_t iterations) {
    if (!(max_temperature > min_temperature)) return min_temperature;
    const double log_low = std::log(min_temperature);
    const double log_high = std::log(max_temperature);
    const double best = golden_section_min(
        log_low, log_high, iterations,
        [&samples](double log_temperature) {
            return temperature_binary_nll(samples, std::exp(log_temperature));
        });
    return clamp_value(std::exp(best), min_temperature, max_temperature);
}

double platt_nll(const std::vector<Sample> & samples, double a, double b,
                 double l2) {
    double total = 0.0;
    for (const Sample & sample : samples) {
        const double q = sigmoid(a * logit_probability(sample.score) + b);
        total += binary_nll(q, sample.correct);
    }
    return total + 0.5 * l2 * ((a - 1.0) * (a - 1.0) + b * b);
}

void fit_platt(const std::vector<Sample> & samples, double l2,
               uint32_t iterations, double & out_a, double & out_b) {
    double a = 1.0;
    double b = 0.0;
    double current = platt_nll(samples, a, b, l2);
    for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
        double grad_a = 0.0, grad_b = 0.0;
        double hess_aa = 0.0, hess_ab = 0.0, hess_bb = 0.0;
        for (const Sample & sample : samples) {
            const double x = logit_probability(sample.score);
            const double q = sigmoid(a * x + b);
            const double residual = q - static_cast<double>(sample.correct);
            grad_a += residual * x;
            grad_b += residual;
            const double weight = q * (1.0 - q);
            hess_aa += weight * x * x;
            hess_ab += weight * x;
            hess_bb += weight;
        }
        grad_a += l2 * (a - 1.0);
        grad_b += l2 * b;
        hess_aa += l2;
        hess_bb += l2;
        const double determinant = hess_aa * hess_bb - hess_ab * hess_ab;
        if (!(std::fabs(determinant) > 1e-18)) break;
        const double delta_a = (-grad_a * hess_bb + grad_b * hess_ab) / determinant;
        const double delta_b = (-grad_b * hess_aa + grad_a * hess_ab) / determinant;
        double step = 1.0;
        bool accepted = false;
        double accepted_a = a;
        double accepted_b = b;
        for (int damping = 0; damping < 40; ++damping) {
            const double candidate_a = clamp_value(a + step * delta_a, 1e-3, 1e3);
            const double candidate_b = clamp_value(b + step * delta_b, -1e3, 1e3);
            const double candidate = platt_nll(samples, candidate_a, candidate_b, l2);
            if (std::isfinite(candidate) && candidate <= current) {
                accepted = true;
                accepted_a = candidate_a;
                accepted_b = candidate_b;
                current = candidate;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) break;
        a = accepted_a;
        b = accepted_b;
        const double movement =
            std::fabs(step * delta_a) + std::fabs(step * delta_b);
        if (movement < 1e-12) break;
    }
    out_a = a;
    out_b = b;
}

void fit_isotonic(const std::vector<Sample> & samples, CalibrationParams & params) {
    std::vector<std::pair<double, double>> points;
    points.reserve(samples.size());
    for (const Sample & sample : samples) {
        points.emplace_back(sample.score, static_cast<double>(sample.correct));
    }
    std::stable_sort(points.begin(), points.end(),
                     [](const std::pair<double, double> & lhs,
                        const std::pair<double, double> & rhs) {
                         return lhs.first < rhs.first;
                     });

    struct Block {
        double weight = 0.0;
        double weighted_label = 0.0;
        double weighted_score = 0.0;
    };

    std::vector<Block> blocks;
    std::size_t index = 0;
    while (index < points.size()) {
        std::size_t next = index;
        double label_sum = 0.0;
        while (next < points.size() && points[next].first == points[index].first) {
            label_sum += points[next].second;
            ++next;
        }
        const double weight = static_cast<double>(next - index);
        blocks.push_back(Block{weight, label_sum, points[index].first * weight});
        index = next;
    }

    std::vector<Block> stacked;
    for (const Block & block : blocks) {
        stacked.push_back(block);
        while (stacked.size() >= 2) {
            Block & last = stacked.back();
            Block & previous = stacked[stacked.size() - 2];
            if (previous.weighted_label / previous.weight <=
                last.weighted_label / last.weight) {
                break;
            }
            previous.weight += last.weight;
            previous.weighted_label += last.weighted_label;
            previous.weighted_score += last.weighted_score;
            stacked.pop_back();
        }
    }

    params.iso_x.clear();
    params.iso_y.clear();
    double previous_y = -1.0;
    for (const Block & block : stacked) {
        const double x = block.weighted_score / block.weight;
        double y = clamp_value(block.weighted_label / block.weight, 1e-6,
                               1.0 - 1e-6);
        if (y < previous_y) y = previous_y;  // float-rounding monotone guard
        previous_y = y;
        params.iso_x.push_back(x);
        params.iso_y.push_back(y);
    }
}

double apply_isotonic(const CalibrationParams & params, double x) {
    if (params.iso_x.empty()) return kNoValue;
    if (x <= params.iso_x.front()) return params.iso_y.front();
    if (x >= params.iso_x.back()) return params.iso_y.back();
    for (std::size_t i = 1; i < params.iso_x.size(); ++i) {
        if (x <= params.iso_x[i]) {
            const double span = params.iso_x[i] - params.iso_x[i - 1];
            const double t = span > 0.0 ? (x - params.iso_x[i - 1]) / span : 0.0;
            const double y =
                params.iso_y[i - 1] + t * (params.iso_y[i] - params.iso_y[i - 1]);
            return clamp_value(y, 0.0, 1.0);
        }
    }
    return params.iso_y.back();
}

double multiclass_nll_at_temperature(
    const std::vector<MulticlassSample> & samples, double temperature) {
    double total = 0.0;
    for (const MulticlassSample & sample : samples) {
        const std::size_t classes = sample.logits.size();
        double maximum = sample.logits[0] / temperature;
        for (std::size_t k = 1; k < classes; ++k) {
            const double value = sample.logits[k] / temperature;
            if (value > maximum) maximum = value;
        }
        double normaliser = 0.0;
        for (std::size_t k = 0; k < classes; ++k) {
            normaliser += std::exp(sample.logits[k] / temperature - maximum);
        }
        const double log_sum = maximum + std::log(normaliser);
        total -= sample.logits[sample.label] / temperature - log_sum;
    }
    return total;
}

double fit_temperature_multiclass(
    const std::vector<MulticlassSample> & samples, double min_temperature,
    double max_temperature, uint32_t iterations) {
    if (!(max_temperature > min_temperature)) return min_temperature;
    const double log_low = std::log(min_temperature);
    const double log_high = std::log(max_temperature);
    const double best = golden_section_min(
        log_low, log_high, iterations,
        [&samples](double log_temperature) {
            return multiclass_nll_at_temperature(samples,
                                                 std::exp(log_temperature));
        });
    return clamp_value(std::exp(best), min_temperature, max_temperature);
}

double classwise_nll(const std::vector<MulticlassSample> & samples,
                     const std::vector<double> & weight,
                     const std::vector<double> & bias, double l2) {
    double total = 0.0;
    const std::size_t classes = weight.size();
    for (const MulticlassSample & sample : samples) {
        double maximum = -std::numeric_limits<double>::infinity();
        std::vector<double> scaled(classes, 0.0);
        for (std::size_t k = 0; k < classes; ++k) {
            scaled[k] = weight[k] * sample.logits[k] + bias[k];
            if (scaled[k] > maximum) maximum = scaled[k];
        }
        double normaliser = 0.0;
        for (std::size_t k = 0; k < classes; ++k) {
            normaliser += std::exp(scaled[k] - maximum);
        }
        const double log_sum = maximum + std::log(normaliser);
        total -= scaled[sample.label] - log_sum;
    }
    double regulariser = 0.0;
    for (std::size_t k = 0; k < classes; ++k) {
        regulariser += (weight[k] - 1.0) * (weight[k] - 1.0) + bias[k] * bias[k];
    }
    return total + 0.5 * l2 * regulariser;
}

void fit_classwise(const std::vector<MulticlassSample> & samples,
                   uint32_t classes, const FitOptions & options,
                   CalibrationParams & params) {
    const std::size_t class_count = classes;
    std::vector<double> weight(class_count, 1.0);
    std::vector<double> bias(class_count, 0.0);

    // Deterministic warm start from the scalar temperature solution.
    const double temperature =
        fit_temperature_multiclass(samples, options.min_temperature,
                                   options.max_temperature, options.max_iterations);
    for (std::size_t k = 0; k < class_count; ++k) {
        weight[k] = 1.0 / temperature;
    }

    std::vector<double> best_weight = weight;
    std::vector<double> best_bias = bias;
    double best_nll = classwise_nll(samples, weight, bias, options.l2);

    for (uint32_t iteration = 0; iteration < options.max_iterations; ++iteration) {
        std::vector<double> grad_weight(class_count, 0.0);
        std::vector<double> grad_bias(class_count, 0.0);
        for (const MulticlassSample & sample : samples) {
            std::vector<double> scaled(class_count, 0.0);
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < class_count; ++k) {
                scaled[k] = weight[k] * sample.logits[k] + bias[k];
                if (scaled[k] > maximum) maximum = scaled[k];
            }
            double normaliser = 0.0;
            for (std::size_t k = 0; k < class_count; ++k) {
                scaled[k] = std::exp(scaled[k] - maximum);
                normaliser += scaled[k];
            }
            for (std::size_t k = 0; k < class_count; ++k) {
                const double probability = scaled[k] / normaliser;
                const double target = k == static_cast<std::size_t>(sample.label)
                                          ? 1.0
                                          : 0.0;
                const double residual = probability - target;
                grad_weight[k] += residual * sample.logits[k];
                grad_bias[k] += residual;
            }
        }
        const double scale = 1.0 / static_cast<double>(samples.size());
        const double step = 0.5 / std::sqrt(static_cast<double>(iteration) + 1.0);
        for (std::size_t k = 0; k < class_count; ++k) {
            weight[k] -= step * (grad_weight[k] * scale + options.l2 * (weight[k] - 1.0));
            bias[k] -= step * (grad_bias[k] * scale + options.l2 * bias[k]);
            weight[k] = clamp_value(weight[k], 1e-2, 1e2);
            bias[k] = clamp_value(bias[k], -50.0, 50.0);
        }
        // Softmax is shift invariant: fix the bias gauge deterministically.
        double mean_bias = 0.0;
        for (std::size_t k = 0; k < class_count; ++k) mean_bias += bias[k];
        mean_bias /= static_cast<double>(class_count);
        for (std::size_t k = 0; k < class_count; ++k) bias[k] -= mean_bias;

        const double nll = classwise_nll(samples, weight, bias, options.l2);
        if (nll < best_nll) {
            best_nll = nll;
            best_weight = weight;
            best_bias = bias;
        }
    }

    params.class_weight = best_weight;
    params.class_bias = best_bias;
}

Status validate_fit_options(const FitOptions & options, std::string & reason) {
    reason.clear();
    const int32_t kind = static_cast<int32_t>(options.kind);
    if (kind < 0 || kind > 4) {
        reason = "invalid-kind";
        return Status::NoData;
    }
    if (!std::isfinite(options.holdout_fraction) ||
        options.holdout_fraction <= 0.0 || options.holdout_fraction >= 1.0) {
        reason = "invalid-holdout-fraction";
        return Status::NoData;
    }
    if (options.bins == 0u || options.bins > kMaxBins) {
        reason = "invalid-bins";
        return Status::NoData;
    }
    if (!std::isfinite(options.min_temperature) ||
        !std::isfinite(options.max_temperature) ||
        options.min_temperature <= 0.0 ||
        options.max_temperature <= options.min_temperature ||
        options.max_temperature > 1e6) {
        reason = "invalid-temperature-bounds";
        return Status::NoData;
    }
    if (options.max_iterations == 0u || options.max_iterations > 100000u) {
        reason = "invalid-iterations";
        return Status::NoData;
    }
    if (!std::isfinite(options.l2) || options.l2 < 0.0) {
        reason = "invalid-l2";
        return Status::NoData;
    }
    return Status::Ok;
}

Status validate_binary_samples(const std::vector<Sample> & samples,
                               std::string & reason) {
    reason.clear();
    if (samples.empty()) {
        reason = "empty";
        return Status::NoData;
    }
    if (samples.size() > kMaxSamples) {
        reason = "too-many-samples";
        return Status::NoData;
    }
    for (const Sample & sample : samples) {
        if (!std::isfinite(sample.score)) {
            reason = "nonfinite";
            return Status::NoData;
        }
        if (sample.score < 0.0 || sample.score > 1.0) {
            reason = "out-of-range";
            return Status::NoData;
        }
        if (sample.correct > 1u) {
            reason = "label-out-of-range";
            return Status::NoData;
        }
    }
    return Status::Ok;
}

Status validate_multiclass_samples(
    const std::vector<MulticlassSample> & samples, uint32_t & classes,
    std::string & reason) {
    reason.clear();
    classes = 0;
    if (samples.empty()) {
        reason = "empty";
        return Status::NoData;
    }
    if (samples.size() > kMaxSamples) {
        reason = "too-many-samples";
        return Status::NoData;
    }
    classes = static_cast<uint32_t>(samples[0].logits.size());
    if (classes < 2u || classes > kMaxClasses) {
        reason = "class-count";
        return Status::NoData;
    }
    for (const MulticlassSample & sample : samples) {
        if (sample.logits.size() != classes) {
            reason = "class-count";
            return Status::NoData;
        }
        if (sample.label >= classes) {
            reason = "label-out-of-range";
            return Status::NoData;
        }
        for (const double value : sample.logits) {
            if (!std::isfinite(value)) {
                reason = "nonfinite";
                return Status::NoData;
            }
            if (std::fabs(value) > kMaxAbsLogit) {
                reason = "out-of-range";
                return Status::NoData;
            }
        }
    }
    return Status::Ok;
}

bool metrics_ok(const Metrics & metrics) {
    return metrics.status == Status::Ok;
}

void fail(FitReport & report, Status status, const std::string & reason) {
    report.status = status;
    report.reason = reason;
}

}  // namespace

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

Metrics binary_metrics(const std::vector<double> & probabilities,
                       const std::vector<uint8_t> & correct, uint32_t bins) {
    Metrics metrics;
    if (probabilities.size() != correct.size()) {
        metrics.reason = "size-mismatch";
        return metrics;
    }
    if (probabilities.empty()) {
        metrics.reason = "empty";
        return metrics;
    }
    if (bins == 0u || bins > kMaxBins) {
        metrics.reason = "invalid-bins";
        return metrics;
    }
    if (probabilities.size() > kMaxSamples) {
        metrics.reason = "too-many-samples";
        return metrics;
    }

    std::vector<double> confidence;
    std::vector<uint8_t> labels;
    confidence.reserve(probabilities.size());
    labels.reserve(probabilities.size());
    double nll = 0.0;
    double brier = 0.0;
    double accuracy = 0.0;
    double confidence_sum = 0.0;
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        const double probability = probabilities[i];
        if (!std::isfinite(probability)) {
            metrics.reason = "nonfinite";
            return metrics;
        }
        if (probability < 0.0 || probability > 1.0) {
            metrics.reason = "out-of-range";
            return metrics;
        }
        const uint8_t label = correct[i];
        if (label > 1u) {
            metrics.reason = "label-out-of-range";
            return metrics;
        }
        nll += binary_nll(probability, label);
        const double difference = probability - static_cast<double>(label);
        brier += difference * difference;
        accuracy += static_cast<double>(label);
        confidence_sum += probability;
        confidence.push_back(probability);
        labels.push_back(label);
    }
    const double count = static_cast<double>(probabilities.size());
    metrics.status = Status::Ok;
    metrics.reason.clear();
    metrics.count = probabilities.size();
    metrics.nll = nll / count;
    metrics.brier = brier / count;
    metrics.accuracy = accuracy / count;
    metrics.mean_confidence = confidence_sum / count;
    fill_reliability(metrics, confidence, labels, bins);
    return metrics;
}

Metrics multiclass_metrics(const std::vector<std::vector<double>> & probabilities,
                           const std::vector<uint32_t> & labels, uint32_t bins) {
    Metrics metrics;
    if (probabilities.size() != labels.size()) {
        metrics.reason = "size-mismatch";
        return metrics;
    }
    if (probabilities.empty()) {
        metrics.reason = "empty";
        return metrics;
    }
    if (bins == 0u || bins > kMaxBins) {
        metrics.reason = "invalid-bins";
        return metrics;
    }
    if (probabilities.size() > kMaxSamples) {
        metrics.reason = "too-many-samples";
        return metrics;
    }
    const std::size_t classes = probabilities[0].size();
    if (classes < 2u || classes > kMaxClasses) {
        metrics.reason = "class-count";
        return metrics;
    }

    std::vector<double> confidence;
    std::vector<uint8_t> correct;
    confidence.reserve(probabilities.size());
    correct.reserve(probabilities.size());
    double nll = 0.0;
    double brier = 0.0;
    double accuracy = 0.0;
    double confidence_sum = 0.0;
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        const std::vector<double> & row = probabilities[i];
        if (row.size() != classes) {
            metrics.reason = "class-count";
            return metrics;
        }
        if (labels[i] >= classes) {
            metrics.reason = "label-out-of-range";
            return metrics;
        }
        double sum = 0.0;
        for (const double value : row) {
            if (!std::isfinite(value)) {
                metrics.reason = "nonfinite";
                return metrics;
            }
            if (value < 0.0 || value > 1.0) {
                metrics.reason = "out-of-range";
                return metrics;
            }
            sum += value;
        }
        if (std::fabs(sum - 1.0) > 1e-6) {
            metrics.reason = "not-a-distribution";
            return metrics;
        }
        std::size_t top = 0;
        for (std::size_t k = 1; k < classes; ++k) {
            if (row[k] > row[top]) top = k;
        }
        const bool is_correct = top == static_cast<std::size_t>(labels[i]);
        confidence.push_back(row[top]);
        correct.push_back(is_correct ? 1u : 0u);
        confidence_sum += row[top];
        accuracy += is_correct ? 1.0 : 0.0;
        const double true_probability = row[labels[i]];
        nll -= std::log(clamp_value(true_probability, kProbabilityEpsilon,
                                    1.0 - kProbabilityEpsilon));
        for (std::size_t k = 0; k < classes; ++k) {
            const double target = k == static_cast<std::size_t>(labels[i]) ? 1.0 : 0.0;
            const double difference = row[k] - target;
            brier += difference * difference;
        }
    }
    const double count = static_cast<double>(probabilities.size());
    metrics.status = Status::Ok;
    metrics.reason.clear();
    metrics.count = probabilities.size();
    metrics.nll = nll / count;
    metrics.brier = brier / count;
    metrics.accuracy = accuracy / count;
    metrics.mean_confidence = confidence_sum / count;
    fill_reliability(metrics, confidence, correct, bins);
    return metrics;
}

std::vector<double> softmax(const std::vector<double> & logits) {
    std::vector<double> out(logits.size(), kNoValue);
    if (logits.empty()) return out;
    double maximum = logits[0];
    for (const double value : logits) {
        if (!std::isfinite(value)) {
            std::fill(out.begin(), out.end(), kNoValue);
            return out;
        }
        if (value > maximum) maximum = value;
    }
    double normaliser = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        out[i] = std::exp(logits[i] - maximum);
        normaliser += out[i];
    }
    if (!std::isfinite(normaliser) || normaliser <= 0.0) {
        std::fill(out.begin(), out.end(), kNoValue);
        return out;
    }
    for (double & value : out) value /= normaliser;
    return out;
}

// ---------------------------------------------------------------------------
// Splitting
// ---------------------------------------------------------------------------

Status make_split(std::size_t count, double holdout_fraction, uint64_t seed,
                  Split & out, std::string & reason) {
    reason.clear();
    out = Split{};
    if (count < 2u) {
        reason = "insufficient";
        return Status::NoData;
    }
    if (!std::isfinite(holdout_fraction) || holdout_fraction <= 0.0 ||
        holdout_fraction >= 1.0) {
        reason = "invalid-holdout-fraction";
        return Status::NoData;
    }
    std::vector<std::size_t> indices(count);
    for (std::size_t i = 0; i < count; ++i) indices[i] = i;
    uint64_t state = seed != 0u ? seed : 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = count; i > 1u; --i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const std::size_t j =
            static_cast<std::size_t>((state >> 33) % static_cast<uint64_t>(i));
        std::swap(indices[i - 1u], indices[j]);
    }
    std::size_t holdout_count = static_cast<std::size_t>(
        std::llround(holdout_fraction * static_cast<double>(count)));
    if (holdout_count < 1u) holdout_count = 1u;
    if (holdout_count >= count) holdout_count = count - 1u;
    out.holdout.assign(indices.begin(),
                       indices.begin() + static_cast<std::ptrdiff_t>(holdout_count));
    out.train.assign(indices.begin() + static_cast<std::ptrdiff_t>(holdout_count),
                     indices.end());
    std::sort(out.train.begin(), out.train.end());
    std::sort(out.holdout.begin(), out.holdout.end());
    return Status::Ok;
}

Status validate_split(const Split & split, std::size_t count,
                      std::string & reason) {
    reason.clear();
    if (split.train.empty()) {
        reason = "empty-train";
        return Status::NoData;
    }
    if (split.holdout.empty()) {
        reason = "empty-holdout";
        return Status::NoData;
    }
    std::vector<uint8_t> seen(count, 0u);
    for (const std::size_t index : split.train) {
        if (index >= count) {
            reason = "index-out-of-range";
            return Status::NoData;
        }
        if (seen[index] != 0u) {
            reason = "duplicate-index";
            return Status::Rejected;
        }
        seen[index] = 1u;
    }
    for (const std::size_t index : split.holdout) {
        if (index >= count) {
            reason = "index-out-of-range";
            return Status::NoData;
        }
        if (seen[index] != 0u) {
            reason = "leakage";
            return Status::Rejected;
        }
        seen[index] = 1u;
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Parameters: seal / serialize / deserialize / validate
// ---------------------------------------------------------------------------

void seal(CalibrationParams & params) { params.digest = compute_digest(params); }

std::string serialize(const CalibrationParams & params) {
    std::string text = params_payload(params);
    text += "digest=";
    if (!params.digest.empty()) {
        text += "sha256:";
        text += params.digest;
    }
    text += '\n';
    return text;
}

Status deserialize(const std::string & text, CalibrationParams & out,
                   std::string & reason) {
    reason.clear();
    out = CalibrationParams{};
    if (text.empty()) {
        reason = "empty-serialization";
        return Status::NoData;
    }

    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start < text.size()) {
        const std::size_t newline = text.find('\n', start);
        const std::string line = text.substr(
            start, newline == std::string::npos ? std::string::npos
                                               : newline - start);
        if (!line.empty()) lines.push_back(line);
        if (newline == std::string::npos) break;
        start = newline + 1;
    }
    if (lines.empty() || lines[0] != "cyber-llama-calibration-v1") {
        reason = "invalid-header";
        return Status::NoData;
    }

    std::map<std::string, std::string> fields;
    for (std::size_t i = 1; i < lines.size(); ++i) {
        const std::size_t equals = lines[i].find('=');
        if (equals == std::string::npos || equals == 0u) {
            reason = "invalid-line";
            return Status::NoData;
        }
        const std::string key = lines[i].substr(0, equals);
        const std::string value = lines[i].substr(equals + 1u);
        if (!fields.emplace(key, value).second) {
            reason = "duplicate-key";
            return Status::NoData;
        }
    }

    static const char * const required[] = {
        "kind",        "train_samples", "temperature", "platt_a",
        "platt_b",     "classes",       "iso_x",       "iso_y",
        "class_weight", "class_bias",   "digest",
    };
    for (const char * key : required) {
        if (fields.find(key) == fields.end()) {
            reason = std::string("missing-") + key;
            return Status::NoData;
        }
    }
    if (fields.size() != sizeof(required) / sizeof(required[0])) {
        reason = "unknown-key";
        return Status::NoData;
    }

    CalibrationParams params;
    if (!kind_from_name(fields["kind"], params.kind)) {
        reason = "invalid-kind";
        return Status::NoData;
    }
    if (!parse_u64(fields["train_samples"], params.train_samples)) {
        reason = "invalid-train-samples";
        return Status::NoData;
    }
    if (!parse_double(fields["temperature"], params.temperature)) {
        reason = "invalid-temperature";
        return Status::NoData;
    }
    if (!parse_double(fields["platt_a"], params.platt_a)) {
        reason = "invalid-platt-a";
        return Status::NoData;
    }
    if (!parse_double(fields["platt_b"], params.platt_b)) {
        reason = "invalid-platt-b";
        return Status::NoData;
    }
    if (!parse_u32(fields["classes"], params.classes)) {
        reason = "invalid-classes";
        return Status::NoData;
    }
    if (!split_doubles(fields["iso_x"], params.iso_x) ||
        !split_doubles(fields["iso_y"], params.iso_y) ||
        !split_doubles(fields["class_weight"], params.class_weight) ||
        !split_doubles(fields["class_bias"], params.class_bias)) {
        reason = "invalid-number-list";
        return Status::NoData;
    }

    const std::string & digest_field = fields["digest"];
    if (digest_field.empty()) {
        reason = "unsealed";
        return Status::NoData;
    }
    if (digest_field.rfind("sha256:", 0) != 0 || digest_field.size() != 71u) {
        reason = "invalid-digest";
        return Status::NoData;
    }
    const std::string provided = digest_field.substr(7u);
    if (!is_lower_hex(provided)) {
        reason = "invalid-digest";
        return Status::NoData;
    }
    if (compute_digest(params) != provided) {
        reason = "tamper";
        return Status::Rejected;
    }
    params.digest = provided;

    const Status validated = validate_params(params, reason);
    if (validated != Status::Ok) return validated;
    out = params;
    return Status::Ok;
}

Status validate_params(const CalibrationParams & params, std::string & reason) {
    reason.clear();
    const int32_t kind = static_cast<int32_t>(params.kind);
    if (kind < 0 || kind > 4) {
        reason = "invalid-kind";
        return Status::NoData;
    }
    if (!std::isfinite(params.temperature) || !std::isfinite(params.platt_a) ||
        !std::isfinite(params.platt_b)) {
        reason = "nonfinite";
        return Status::NoData;
    }
    if (params.temperature <= 0.0 || params.temperature > 1e6) {
        reason = "temperature-out-of-range";
        return Status::NoData;
    }
    if (std::fabs(params.platt_a) > 1e6 || std::fabs(params.platt_b) > 1e6) {
        reason = "platt-out-of-range";
        return Status::NoData;
    }
    switch (params.kind) {
        case CalibratorKind::Identity:
            return Status::Ok;
        case CalibratorKind::Temperature:
            return Status::Ok;
        case CalibratorKind::Platt:
            if (params.platt_a <= 0.0) {
                reason = "nonmonotone-platt";
                return Status::Rejected;
            }
            return Status::Ok;
        case CalibratorKind::Isotonic: {
            if (params.iso_x.empty() || params.iso_y.empty()) {
                reason = "empty-isotonic";
                return Status::NoData;
            }
            if (params.iso_x.size() != params.iso_y.size()) {
                reason = "size-mismatch";
                return Status::NoData;
            }
            if (params.iso_x.size() > kMaxSamples) {
                reason = "too-many-knots";
                return Status::NoData;
            }
            for (std::size_t i = 0; i < params.iso_x.size(); ++i) {
                if (!std::isfinite(params.iso_x[i]) ||
                    !std::isfinite(params.iso_y[i])) {
                    reason = "nonfinite";
                    return Status::NoData;
                }
                if (params.iso_x[i] < 0.0 || params.iso_x[i] > 1.0 ||
                    params.iso_y[i] < 0.0 || params.iso_y[i] > 1.0) {
                    reason = "out-of-range";
                    return Status::NoData;
                }
            }
            for (std::size_t i = 1; i < params.iso_x.size(); ++i) {
                if (!(params.iso_x[i] > params.iso_x[i - 1])) {
                    reason = "nonmonotone-isotonic";
                    return Status::Rejected;
                }
                if (params.iso_y[i] < params.iso_y[i - 1]) {
                    reason = "nonmonotone-isotonic";
                    return Status::Rejected;
                }
            }
            return Status::Ok;
        }
        case CalibratorKind::Classwise: {
            if (params.classes < 2u || params.classes > kMaxClasses) {
                reason = "class-count";
                return Status::NoData;
            }
            if (params.class_weight.size() != params.classes ||
                params.class_bias.size() != params.classes) {
                reason = "size-mismatch";
                return Status::NoData;
            }
            for (std::size_t k = 0; k < params.classes; ++k) {
                if (!std::isfinite(params.class_weight[k]) ||
                    !std::isfinite(params.class_bias[k])) {
                    reason = "nonfinite";
                    return Status::NoData;
                }
                if (params.class_weight[k] <= 0.0) {
                    reason = "nonpositive-weight";
                    return Status::Rejected;
                }
                if (std::fabs(params.class_weight[k]) > 1e6 ||
                    std::fabs(params.class_bias[k]) > 1e6) {
                    reason = "out-of-range";
                    return Status::NoData;
                }
            }
            return Status::Ok;
        }
    }
    reason = "invalid-kind";
    return Status::NoData;
}

// ---------------------------------------------------------------------------
// Apply
// ---------------------------------------------------------------------------

Status apply(const CalibrationParams & params, double probability, double & out,
             std::string & reason) {
    out = kNoValue;
    const Status validated = validate_params(params, reason);
    if (validated != Status::Ok) return validated;
    if (!std::isfinite(probability)) {
        reason = "nonfinite-probability";
        return Status::NoData;
    }
    if (probability < 0.0 || probability > 1.0) {
        reason = "probability-out-of-range";
        return Status::NoData;
    }
    switch (params.kind) {
        case CalibratorKind::Identity:
            out = probability;
            return Status::Ok;
        case CalibratorKind::Temperature:
            out = sigmoid(logit_probability(probability) / params.temperature);
            return Status::Ok;
        case CalibratorKind::Platt:
            out = sigmoid(params.platt_a * logit_probability(probability) +
                          params.platt_b);
            return Status::Ok;
        case CalibratorKind::Isotonic:
            out = apply_isotonic(params, probability);
            return Status::Ok;
        case CalibratorKind::Classwise:
            reason = "kind-not-supported";
            return Status::NoData;
    }
    reason = "invalid-kind";
    return Status::NoData;
}

Status apply_logits(const CalibrationParams & params,
                    const std::vector<double> & logits,
                    std::vector<double> & out, std::string & reason) {
    out.clear();
    const Status validated = validate_params(params, reason);
    if (validated != Status::Ok) return validated;
    if (logits.empty()) {
        reason = "empty-logits";
        return Status::NoData;
    }
    if (logits.size() > kMaxClasses) {
        reason = "class-count";
        return Status::NoData;
    }
    for (const double value : logits) {
        if (!std::isfinite(value)) {
            reason = "nonfinite";
            return Status::NoData;
        }
        if (std::fabs(value) > kMaxAbsLogit) {
            reason = "out-of-range";
            return Status::NoData;
        }
    }

    std::vector<double> scaled = logits;
    switch (params.kind) {
        case CalibratorKind::Identity:
            break;
        case CalibratorKind::Temperature:
            for (double & value : scaled) value /= params.temperature;
            break;
        case CalibratorKind::Classwise: {
            if (logits.size() != params.classes) {
                reason = "class-mismatch";
                return Status::NoData;
            }
            for (std::size_t k = 0; k < scaled.size(); ++k) {
                scaled[k] = params.class_weight[k] * logits[k] +
                            params.class_bias[k];
            }
            break;
        }
        case CalibratorKind::Platt:
        case CalibratorKind::Isotonic:
            reason = "kind-not-supported";
            return Status::NoData;
    }
    out = softmax(scaled);
    for (const double value : out) {
        if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
            out.clear();
            reason = "degenerate-softmax";
            return Status::NoData;
        }
    }
    reason.clear();
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Fit: binary
// ---------------------------------------------------------------------------

FitReport fit_binary(const std::vector<Sample> & samples,
                     const FitOptions & options) {
    FitReport report;
    std::string reason;
    Status status = validate_fit_options(options, reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }
    if (options.kind == CalibratorKind::Classwise) {
        fail(report, Status::NoData, "kind-not-supported");
        return report;
    }
    status = validate_binary_samples(samples, reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }
    status = make_split(samples.size(), options.holdout_fraction,
                        options.split_seed, report.split, reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }
    status = validate_split(report.split, samples.size(), reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }

    std::vector<Sample> train;
    std::vector<Sample> holdout;
    for (const std::size_t index : report.split.train) train.push_back(samples[index]);
    for (const std::size_t index : report.split.holdout) holdout.push_back(samples[index]);

    std::vector<double> train_probabilities;
    std::vector<double> holdout_probabilities;
    std::vector<uint8_t> train_labels;
    std::vector<uint8_t> holdout_labels;
    for (const Sample & sample : train) {
        train_probabilities.push_back(sample.score);
        train_labels.push_back(sample.correct);
    }
    for (const Sample & sample : holdout) {
        holdout_probabilities.push_back(sample.score);
        holdout_labels.push_back(sample.correct);
    }

    report.train_uncalibrated =
        binary_metrics(train_probabilities, train_labels, options.bins);
    report.holdout_uncalibrated =
        binary_metrics(holdout_probabilities, holdout_labels, options.bins);
    if (!metrics_ok(report.train_uncalibrated) ||
        !metrics_ok(report.holdout_uncalibrated)) {
        fail(report, Status::NoData, "metric-failed");
        return report;
    }

    CalibrationParams params;
    params.kind = options.kind;
    params.train_samples = static_cast<uint64_t>(train.size());
    switch (options.kind) {
        case CalibratorKind::Identity:
            break;
        case CalibratorKind::Temperature:
            params.temperature =
                fit_temperature_binary(train, options.min_temperature,
                                       options.max_temperature,
                                       options.max_iterations);
            break;
        case CalibratorKind::Platt:
            fit_platt(train, options.l2, options.max_iterations,
                      params.platt_a, params.platt_b);
            break;
        case CalibratorKind::Isotonic:
            fit_isotonic(train, params);
            break;
        case CalibratorKind::Classwise:
            fail(report, Status::NoData, "kind-not-supported");
            return report;
    }
    status = validate_params(params, reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }
    seal(params);

    std::vector<double> train_calibrated;
    std::vector<double> holdout_calibrated;
    for (const double probability : train_probabilities) {
        double calibrated = kNoValue;
        status = apply(params, probability, calibrated, reason);
        if (status != Status::Ok) {
            fail(report, status, reason);
            return report;
        }
        train_calibrated.push_back(calibrated);
    }
    for (const double probability : holdout_probabilities) {
        double calibrated = kNoValue;
        status = apply(params, probability, calibrated, reason);
        if (status != Status::Ok) {
            fail(report, status, reason);
            return report;
        }
        holdout_calibrated.push_back(calibrated);
    }

    report.train_calibrated =
        binary_metrics(train_calibrated, train_labels, options.bins);
    report.holdout_calibrated =
        binary_metrics(holdout_calibrated, holdout_labels, options.bins);
    if (!metrics_ok(report.train_calibrated) ||
        !metrics_ok(report.holdout_calibrated)) {
        fail(report, Status::NoData, "metric-failed");
        return report;
    }

    report.params = params;
    report.status = Status::Ok;
    report.reason.clear();
    return report;
}

// ---------------------------------------------------------------------------
// Fit: multiclass
// ---------------------------------------------------------------------------

FitReport fit_multiclass(const std::vector<MulticlassSample> & samples,
                         const FitOptions & options) {
    FitReport report;
    std::string reason;
    Status status = validate_fit_options(options, reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }
    if (options.kind == CalibratorKind::Platt ||
        options.kind == CalibratorKind::Isotonic) {
        fail(report, Status::NoData, "kind-not-supported");
        return report;
    }
    uint32_t classes = 0;
    status = validate_multiclass_samples(samples, classes, reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }
    status = make_split(samples.size(), options.holdout_fraction,
                        options.split_seed, report.split, reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }
    status = validate_split(report.split, samples.size(), reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }

    std::vector<MulticlassSample> train;
    std::vector<MulticlassSample> holdout;
    for (const std::size_t index : report.split.train) train.push_back(samples[index]);
    for (const std::size_t index : report.split.holdout) holdout.push_back(samples[index]);

    std::vector<std::vector<double>> train_before;
    std::vector<std::vector<double>> holdout_before;
    std::vector<uint32_t> train_labels;
    std::vector<uint32_t> holdout_labels;
    for (const MulticlassSample & sample : train) {
        train_before.push_back(softmax(sample.logits));
        train_labels.push_back(sample.label);
    }
    for (const MulticlassSample & sample : holdout) {
        holdout_before.push_back(softmax(sample.logits));
        holdout_labels.push_back(sample.label);
    }

    report.train_uncalibrated =
        multiclass_metrics(train_before, train_labels, options.bins);
    report.holdout_uncalibrated =
        multiclass_metrics(holdout_before, holdout_labels, options.bins);
    if (!metrics_ok(report.train_uncalibrated) ||
        !metrics_ok(report.holdout_uncalibrated)) {
        fail(report, Status::NoData, "metric-failed");
        return report;
    }

    CalibrationParams params;
    params.kind = options.kind;
    params.train_samples = static_cast<uint64_t>(train.size());
    switch (options.kind) {
        case CalibratorKind::Identity:
            break;
        case CalibratorKind::Temperature:
            params.temperature =
                fit_temperature_multiclass(train, options.min_temperature,
                                           options.max_temperature,
                                           options.max_iterations);
            break;
        case CalibratorKind::Classwise:
            params.classes = classes;
            fit_classwise(train, classes, options, params);
            break;
        case CalibratorKind::Platt:
        case CalibratorKind::Isotonic:
            fail(report, Status::NoData, "kind-not-supported");
            return report;
    }
    status = validate_params(params, reason);
    if (status != Status::Ok) {
        fail(report, status, reason);
        return report;
    }
    seal(params);

    std::vector<std::vector<double>> train_after;
    std::vector<std::vector<double>> holdout_after;
    for (const MulticlassSample & sample : train) {
        std::vector<double> calibrated;
        status = apply_logits(params, sample.logits, calibrated, reason);
        if (status != Status::Ok) {
            fail(report, status, reason);
            return report;
        }
        train_after.push_back(std::move(calibrated));
    }
    for (const MulticlassSample & sample : holdout) {
        std::vector<double> calibrated;
        status = apply_logits(params, sample.logits, calibrated, reason);
        if (status != Status::Ok) {
            fail(report, status, reason);
            return report;
        }
        holdout_after.push_back(std::move(calibrated));
    }

    report.train_calibrated =
        multiclass_metrics(train_after, train_labels, options.bins);
    report.holdout_calibrated =
        multiclass_metrics(holdout_after, holdout_labels, options.bins);
    if (!metrics_ok(report.train_calibrated) ||
        !metrics_ok(report.holdout_calibrated)) {
        fail(report, Status::NoData, "metric-failed");
        return report;
    }

    report.params = params;
    report.status = Status::Ok;
    report.reason.clear();
    return report;
}

}  // namespace calibration
}  // namespace cyber_llama
