// Classical interference attention - implementation (cyber-llama, R117).
// Deterministic CPU arithmetic only. No quantum state, algorithm or speedup.
// See include/cyber_llama/interference_attention.hpp for the contract.

#include "cyber_llama/interference_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace cyber_llama {
namespace interference {

namespace {

constexpr double kPi    = 3.14159265358979323846;
constexpr double kEps   = 1e-12;
constexpr double kTwoPi = 2.0 * kPi;

bool finite_value(float v) {
    return std::isfinite(v) != 0;
}

bool finite_array(const float * data, size_t count) {
    if (data == nullptr) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!finite_value(data[i])) {
            return false;
        }
    }
    return true;
}

InterferenceStatus validate_row(const AttentionRow & row) {
    if (row.query == nullptr || row.keys == nullptr) {
        return InterferenceStatus::InvalidArgument;
    }
    if (row.n_keys == 0 || row.dim == 0) {
        return InterferenceStatus::EmptyInput;
    }
    if (row.n_keys > kMaxKeys || row.dim > kMaxHeadDim) {
        return InterferenceStatus::DimensionTooLarge;
    }
    const uint64_t elements = static_cast<uint64_t>(row.n_keys) * row.dim;
    if (elements > kMaxAttentionElements) {
        return InterferenceStatus::DimensionTooLarge;
    }
    if (!finite_array(row.query, row.dim)) {
        return InterferenceStatus::NonFiniteInput;
    }
    if (!finite_array(row.keys, elements)) {
        return InterferenceStatus::NonFiniteInput;
    }
    if (row.phases != nullptr && !finite_array(row.phases, row.n_keys)) {
        return InterferenceStatus::NonFiniteInput;
    }
    if (row.values != nullptr && !finite_array(row.values, elements)) {
        return InterferenceStatus::NonFiniteInput;
    }
    return InterferenceStatus::Ok;
}

InterferenceStatus validate_config(const InterferenceConfig & cfg) {
    if (!finite_value(cfg.temperature) || cfg.temperature <= 0.0f) {
        return InterferenceStatus::InvalidArgument;
    }
    if (!finite_value(cfg.phase_scale) ||
        !finite_value(cfg.coherence_gain) ||
        !finite_value(cfg.energy_weight) ||
        !finite_value(cfg.entropy_weight)) {
        return InterferenceStatus::InvalidArgument;
    }
    if (cfg.coherence_gain < 0.0f || cfg.energy_weight < 0.0f ||
        cfg.entropy_weight < 0.0f) {
        return InterferenceStatus::InvalidArgument;
    }
    if (cfg.top_k > kMaxTopK) {
        return InterferenceStatus::InvalidArgument;
    }
    return InterferenceStatus::Ok;
}

InterferenceStatus validate_top_k(uint32_t top_k, uint32_t n_keys) {
    if (top_k > kMaxTopK || top_k > n_keys) {
        return InterferenceStatus::InvalidArgument;
    }
    return InterferenceStatus::Ok;
}

void compute_scores(const AttentionRow & row, std::vector<double> & scores) {
    scores.resize(row.n_keys);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(row.dim));
    for (uint32_t j = 0; j < row.n_keys; ++j) {
        const float * key = row.keys + static_cast<size_t>(j) * row.dim;
        double dot = 0.0;
        for (uint32_t i = 0; i < row.dim; ++i) {
            dot += static_cast<double>(row.query[i]) * static_cast<double>(key[i]);
        }
        scores[j] = dot * inv_sqrt_d;
    }
}

// Deterministic top-k: keep the k largest weights, ties broken by lower index.
void sparsify_top_k(std::vector<double> & weights, uint32_t top_k) {
    const size_t n = weights.size();
    if (top_k == 0 || static_cast<size_t>(top_k) >= n) {
        return;
    }
    std::vector<uint32_t> index(n);
    for (size_t i = 0; i < n; ++i) {
        index[i] = static_cast<uint32_t>(i);
    }
    std::partial_sort(index.begin(), index.begin() + top_k, index.end(),
                      [&weights](uint32_t a, uint32_t b) {
                          if (weights[a] != weights[b]) {
                              return weights[a] > weights[b];
                          }
                          return a < b;
                      });
    std::vector<double> kept(n, 0.0);
    for (uint32_t r = 0; r < top_k; ++r) {
        kept[index[r]] = weights[index[r]];
    }
    weights.swap(kept);
}

// Softmax of the scores at temperature T with optional top-k sparsification.
bool compute_softmax(const std::vector<double> & scores, double temperature,
                     uint32_t top_k, std::vector<double> & weights) {
    const size_t n = scores.size();
    weights.assign(n, 0.0);
    if (n == 0) {
        return false;
    }
    double smax = scores[0];
    for (size_t j = 1; j < n; ++j) {
        smax = std::max(smax, scores[j]);
    }
    double total = 0.0;
    for (size_t j = 0; j < n; ++j) {
        const double e = std::exp((scores[j] - smax) / temperature);
        weights[j] = e;
        total += e;
    }
    if (!(total > kEps) || !std::isfinite(total)) {
        return false;
    }
    for (double & w : weights) {
        w /= total;
    }
    sparsify_top_k(weights, top_k);
    double z = 0.0;
    for (double w : weights) {
        z += w;
    }
    if (!(z > kEps) || !std::isfinite(z)) {
        return false;
    }
    for (double & w : weights) {
        w /= z;
    }
    return true;
}

uint32_t nonzero_count(const std::vector<double> & weights) {
    uint32_t count = 0;
    for (double w : weights) {
        if (w > 0.0) {
            ++count;
        }
    }
    return count;
}

void summarize(const std::vector<double> & weights,
               const std::vector<double> & scores,
               AttentionTelemetry & telemetry) {
    const size_t n = weights.size();
    double entropy = 0.0;
    double expected = 0.0;
    double max_w = 0.0;
    double sum_w = 0.0;
    for (size_t j = 0; j < n; ++j) {
        const double w = weights[j];
        sum_w += w;
        max_w = std::max(max_w, w);
        expected += w * scores[j];
        if (w > 0.0) {
            entropy -= w * std::log(w);
        }
    }
    telemetry.entropy = entropy;
    telemetry.normalized_entropy =
            (n > 1) ? entropy / std::log(static_cast<double>(n)) : 0.0;
    telemetry.expected_energy = expected;
    telemetry.max_weight = max_w;
    telemetry.weight_sum = sum_w;
    telemetry.top_k_kept = nonzero_count(weights);
}

void write_weights(const std::vector<double> & weights, float * out) {
    for (size_t j = 0; j < weights.size(); ++j) {
        out[j] = static_cast<float>(weights[j]);
    }
}

void mix_values(const AttentionRow & row, const std::vector<double> & weights,
                float * out) {
    for (uint32_t i = 0; i < row.dim; ++i) {
        double acc = 0.0;
        for (uint32_t j = 0; j < row.n_keys; ++j) {
            acc += weights[j] *
                   static_cast<double>(row.values[static_cast<size_t>(j) * row.dim + i]);
        }
        out[i] = static_cast<float>(acc);
    }
}

uint64_t fnv1a64(std::string_view data) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : data) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

void sha256_block(uint32_t h[8], const uint8_t * p) {
    static const uint32_t k[64] = {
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
    uint32_t w[64];
    for (uint32_t i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) |
               (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(p[4 * i + 2]) << 8) |
               static_cast<uint32_t>(p[4 * i + 3]);
    }
    for (uint32_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

} // namespace

// -----------------------------------------------------------------------------
// Status strings
// -----------------------------------------------------------------------------

const char * interference_status_reason(InterferenceStatus status) {
    switch (status) {
        case InterferenceStatus::Ok:                return "OK";
        case InterferenceStatus::InvalidArgument:   return "NODATA:invalid-argument";
        case InterferenceStatus::NonFiniteInput:    return "NODATA:non-finite-input";
        case InterferenceStatus::EmptyInput:        return "NODATA:empty-input";
        case InterferenceStatus::Degenerate:        return "NODATA:degenerate";
        case InterferenceStatus::DimensionTooLarge: return "NODATA:dimension-too-large";
    }
    return "NODATA:unknown-status";
}

const char * interference_execution_class() {
    return "CLASSICAL-CPU:complex-amplitude-attention";
}

const char * interference_mode_name(InterferenceMode mode) {
    switch (mode) {
        case InterferenceMode::Interference:    return "interference";
        case InterferenceMode::SoftmaxControl:  return "softmax-control";
        case InterferenceMode::FallbackSoftmax: return "fallback-softmax";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Receipt / SHA
// -----------------------------------------------------------------------------

std::string telemetry_receipt_line(const AttentionTelemetry & telemetry) {
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "ia1;mode=%s;status=%s;keys=%u;dim=%u;topk=%u;fb=%d;"
                  "coh=%.17g;inc=%.17g;vis=%.17g;mph=%.17g;"
                  "H=%.17g;Hn=%.17g;E=%.17g;wmax=%.17g;wsum=%.17g",
                  interference_mode_name(telemetry.mode),
                  interference_status_reason(telemetry.status),
                  telemetry.keys, telemetry.dim, telemetry.top_k_kept,
                  telemetry.fallback_triggered ? 1 : 0,
                  telemetry.coherent_energy, telemetry.incoherent_energy,
                  telemetry.visibility, telemetry.mean_phase_cos,
                  telemetry.entropy, telemetry.normalized_entropy,
                  telemetry.expected_energy, telemetry.max_weight,
                  telemetry.weight_sum);
    return std::string(buf);
}

std::string receipt_sha256_hex(std::string_view data) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const size_t len = data.size();
    const size_t padded = ((len + 8) / 64 + 1) * 64;
    std::vector<uint8_t> msg(padded, 0);
    for (size_t i = 0; i < len; ++i) {
        msg[i] = static_cast<uint8_t>(data[i]);
    }
    msg[len] = 0x80u;
    const uint64_t bits = static_cast<uint64_t>(len) * 8u;
    for (uint32_t i = 0; i < 8; ++i) {
        msg[padded - 1 - i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xffu);
    }
    for (size_t off = 0; off < padded; off += 64) {
        sha256_block(h, msg.data() + off);
    }
    char hex[65];
    std::snprintf(hex, sizeof(hex),
                  "%08x%08x%08x%08x%08x%08x%08x%08x",
                  h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
    return std::string(hex);
}

std::string telemetry_receipt_sha256(const AttentionTelemetry & telemetry) {
    return receipt_sha256_hex(telemetry_receipt_line(telemetry));
}

// -----------------------------------------------------------------------------
// Softmax control
// -----------------------------------------------------------------------------

InterferenceStatus softmax_weights(
        const AttentionRow & row, float temperature, uint32_t top_k,
        float * out_weights, AttentionTelemetry * telemetry) {
    if (telemetry != nullptr) {
        *telemetry = AttentionTelemetry{};
    }
    if (out_weights == nullptr) {
        return InterferenceStatus::InvalidArgument;
    }
    InterferenceStatus status = validate_row(row);
    if (status == InterferenceStatus::Ok &&
        (!finite_value(temperature) || temperature <= 0.0f)) {
        status = InterferenceStatus::InvalidArgument;
    }
    if (status == InterferenceStatus::Ok) {
        status = validate_top_k(top_k, row.n_keys);
    }
    if (status != InterferenceStatus::Ok) {
        if (telemetry != nullptr) {
            telemetry->status = status;
        }
        return status;
    }

    std::vector<double> scores;
    compute_scores(row, scores);
    std::vector<double> weights;
    if (!compute_softmax(scores, temperature, top_k, weights)) {
        if (telemetry != nullptr) {
            telemetry->status = InterferenceStatus::Degenerate;
        }
        return InterferenceStatus::Degenerate;
    }
    write_weights(weights, out_weights);

    if (telemetry != nullptr) {
        telemetry->status = InterferenceStatus::Ok;
        telemetry->mode = InterferenceMode::SoftmaxControl;
        telemetry->keys = row.n_keys;
        telemetry->dim = row.dim;
        summarize(weights, scores, *telemetry);
        telemetry->receipt_fnv1a64 = fnv1a64(telemetry_receipt_line(*telemetry));
    }
    return InterferenceStatus::Ok;
}

InterferenceStatus softmax_attention(
        const AttentionRow & row, float temperature, uint32_t top_k,
        float * out_values, AttentionTelemetry * telemetry) {
    if (out_values == nullptr || row.values == nullptr) {
        if (telemetry != nullptr) {
            *telemetry = AttentionTelemetry{};
            telemetry->status = InterferenceStatus::InvalidArgument;
        }
        return InterferenceStatus::InvalidArgument;
    }
    std::vector<float> weights(row.n_keys);
    const InterferenceStatus status = softmax_weights(
            row, temperature, top_k, weights.data(), telemetry);
    if (status != InterferenceStatus::Ok) {
        return status;
    }
    std::vector<double> wd(weights.begin(), weights.end());
    mix_values(row, wd, out_values);
    return InterferenceStatus::Ok;
}

// -----------------------------------------------------------------------------
// Interference attention
// -----------------------------------------------------------------------------

InterferenceStatus interference_weights(
        const AttentionRow & row, const InterferenceConfig & config,
        float * out_weights, AttentionTelemetry * telemetry) {
    if (telemetry != nullptr) {
        *telemetry = AttentionTelemetry{};
    }
    if (out_weights == nullptr) {
        return InterferenceStatus::InvalidArgument;
    }
    InterferenceStatus status = validate_row(row);
    if (status == InterferenceStatus::Ok) {
        status = validate_config(config);
    }
    if (status == InterferenceStatus::Ok) {
        status = validate_top_k(config.top_k, row.n_keys);
    }
    if (status != InterferenceStatus::Ok) {
        if (telemetry != nullptr) {
            telemetry->status = status;
        }
        return status;
    }

    const uint32_t n = row.n_keys;
    const double temperature = static_cast<double>(config.temperature);
    std::vector<double> scores;
    compute_scores(row, scores);

    // Matched control (also the fallback distribution).
    std::vector<double> control;
    const bool control_ok = compute_softmax(scores, temperature, config.top_k, control);

    // Complex amplitudes a_j = mag_j * exp(i theta_j), max-subtracted so that
    // mag_j <= 1 and the coherent sum is bounded by n.
    double smax = scores[0];
    for (uint32_t j = 1; j < n; ++j) {
        smax = std::max(smax, scores[j]);
    }
    std::vector<double> theta(n);
    std::vector<double> mag(n);
    double a_re = 0.0;
    double a_im = 0.0;
    double incoherent = 0.0;
    for (uint32_t j = 0; j < n; ++j) {
        mag[j] = std::exp((scores[j] - smax) / (2.0 * temperature));
        const double raw = (row.phases != nullptr)
                ? static_cast<double>(row.phases[j])
                : static_cast<double>(config.phase_scale) * scores[j];
        theta[j] = std::remainder(raw, kTwoPi);
        a_re += mag[j] * std::cos(theta[j]);
        a_im += mag[j] * std::sin(theta[j]);
        incoherent += mag[j] * mag[j];
    }
    const double coherent = a_re * a_re + a_im * a_im;
    const double a_abs = std::sqrt(coherent);
    double visibility = 0.0;
    if (incoherent > kEps) {
        visibility = coherent / incoherent;
        visibility = std::min(1.0, std::max(0.0, visibility));
    }
    const double mean_phase_cos = (a_abs > kEps) ? (a_re / a_abs) : 0.0;
    const double coherent_phase = (a_abs > kEps) ? std::atan2(a_im, a_re) : 0.0;
    const double lambda = (a_abs > kEps)
            ? static_cast<double>(config.coherence_gain) * visibility
            : 0.0;

    // Modulated weights. Born weights equal the control, so lambda = 0 is the
    // control exactly.
    std::vector<double> weights(n, 0.0);
    bool degenerate = !control_ok;
    for (uint32_t j = 0; j < n; ++j) {
        if (!control_ok) {
            break;
        }
        const double factor = 1.0 + lambda * std::cos(theta[j] - coherent_phase);
        const double w = control[j] * factor;
        if (!std::isfinite(w) || w < 0.0) {
            degenerate = true;
            break;
        }
        weights[j] = w;
    }

    // One explicit mirror step for the optional regularizers:
    //   q_j = p_j * exp(-energy_weight * (s_j - <s>))
    //   w_j = q_j^(1 / (1 + entropy_weight))   (entropy tempering, when > 0)
    // p_j is the pre-regularizer normalized weight; the final renormalization
    // below restores the partition.
    if (!degenerate &&
        (config.energy_weight > 0.0f || config.entropy_weight > 0.0f)) {
        double z0 = 0.0;
        for (double w : weights) {
            z0 += w;
        }
        if (!(z0 > kEps) || !std::isfinite(z0)) {
            degenerate = true;
        } else {
            double mean_score = 0.0;
            for (uint32_t j = 0; j < n; ++j) {
                mean_score += (weights[j] / z0) * scores[j];
            }
            for (uint32_t j = 0; j < n; ++j) {
                const double p = weights[j] / z0;
                double q = p * std::exp(
                        -static_cast<double>(config.energy_weight) *
                        (scores[j] - mean_score));
                if (config.entropy_weight > 0.0f && q > 0.0) {
                    q = std::pow(q, 1.0 / (1.0 + static_cast<double>(config.entropy_weight)));
                }
                weights[j] = q;
            }
        }
    }

    // Sparsify, then renormalize.
    if (!degenerate) {
        sparsify_top_k(weights, config.top_k);
    }
    double z = 0.0;
    if (!degenerate) {
        for (double w : weights) {
            if (!std::isfinite(w) || w < 0.0) {
                degenerate = true;
                break;
            }
            z += w;
        }
        if (!(z > kEps) || !std::isfinite(z)) {
            degenerate = true;
        }
    }

    bool fallback = false;
    if (degenerate) {
        if (!config.fallback_to_softmax || !control_ok) {
            if (telemetry != nullptr) {
                telemetry->status = InterferenceStatus::Degenerate;
                telemetry->keys = n;
                telemetry->dim = row.dim;
            }
            return InterferenceStatus::Degenerate;
        }
        weights = control;
        fallback = true;
        z = 0.0;
        for (double w : weights) {
            z += w;
        }
    }
    for (double & w : weights) {
        w /= z;
    }
    write_weights(weights, out_weights);

    if (telemetry != nullptr) {
        telemetry->status = InterferenceStatus::Ok;
        telemetry->mode = fallback ? InterferenceMode::FallbackSoftmax
                                   : InterferenceMode::Interference;
        telemetry->keys = n;
        telemetry->dim = row.dim;
        telemetry->fallback_triggered = fallback;
        telemetry->coherent_energy = coherent;
        telemetry->incoherent_energy = incoherent;
        telemetry->visibility = visibility;
        telemetry->mean_phase_cos = mean_phase_cos;
        summarize(weights, scores, *telemetry);
        telemetry->receipt_fnv1a64 = fnv1a64(telemetry_receipt_line(*telemetry));
    }
    return InterferenceStatus::Ok;
}

InterferenceStatus interference_attention(
        const AttentionRow & row, const InterferenceConfig & config,
        float * out_values, AttentionTelemetry * telemetry) {
    if (out_values == nullptr || row.values == nullptr) {
        if (telemetry != nullptr) {
            *telemetry = AttentionTelemetry{};
            telemetry->status = InterferenceStatus::InvalidArgument;
        }
        return InterferenceStatus::InvalidArgument;
    }
    std::vector<float> weights(row.n_keys);
    const InterferenceStatus status = interference_weights(
            row, config, weights.data(), telemetry);
    if (status != InterferenceStatus::Ok) {
        return status;
    }
    std::vector<double> wd(weights.begin(), weights.end());
    mix_values(row, wd, out_values);
    return InterferenceStatus::Ok;
}

} // namespace interference
} // namespace cyber_llama
