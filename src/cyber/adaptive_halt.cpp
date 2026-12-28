// Clean-room deterministic risk-controlled adaptive halting / calibration.
// Classical CPU scalar arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/adaptive_halt.hpp for the contract.

#include "cyber_llama/adaptive_halt.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace cyber_llama {
namespace adaptive_halt {

namespace {

constexpr double kMinProbability = 1.0e-9;
constexpr double kMaxProbability = 1.0 - 1.0e-9;
constexpr double kMaxLogE = 230.0;  // exp(230) ~ 7.7e99, strictly finite
constexpr double kMinLogE = -700.0; // exp(-700) ~ 9.9e-305, non-zero finite
constexpr uint32_t kSha256DigestBytes = 32u;

inline bool finite(double v) noexcept {
    return std::isfinite(v);
}

inline double clamp01(double v) noexcept {
    if (!finite(v)) return 0.0;
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

inline double clamp_value(double v, double lo, double hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double sigmoid_bounded(double z) noexcept {
    if (std::isnan(z)) return 0.5;
    if (!finite(z)) return z > 0.0 ? kMaxProbability : kMinProbability;
    if (z >= 40.0) return kMaxProbability;
    if (z <= -40.0) return kMinProbability;
    const double p = 1.0 / (1.0 + std::exp(-z));
    if (!finite(p)) return z > 0.0 ? kMaxProbability : kMinProbability;
    return clamp_value(p, kMinProbability, kMaxProbability);
}

double residual_quality(double residual, double scale) noexcept {
    if (!finite(residual) || residual < 0.0 || !finite(scale) || scale <= 0.0) {
        return 0.0;
    }
    if (residual == 0.0) return 1.0;
    const double ratio = residual / scale;
    if (!finite(ratio)) return 0.0;
    if (ratio <= 0.0) return 1.0; // underflow of a tiny positive ratio
    const double q = 1.0 / (1.0 + ratio);
    if (!finite(q)) return 0.0;
    return clamp01(q);
}

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex ---------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0;
        if (buffer_len_ > 0) {
            const size_t need = 64u - buffer_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buffer_ + buffer_len_, data, take);
            buffer_len_ += take;
            offset += take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0;
            }
        }
        while (offset + 64u <= len) {
            transform(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            const size_t rem = len - offset;
            std::memcpy(buffer_, data + offset, rem);
            buffer_len_ = rem;
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bit_len = total_bytes_ * 8u;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56u) {
            while (buffer_len_ < 64u) buffer_[buffer_len_++] = 0u;
            transform(buffer_);
            buffer_len_ = 0u;
        }
        while (buffer_len_ < 56u) buffer_[buffer_len_++] = 0u;
        uint8_t len_be[8];
        for (size_t i = 0; i < 8u; ++i) {
            len_be[7u - i] = static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0;
        for (size_t i = 0; i < 8u; ++i) {
            out[4u * i] = static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
            out[4u * i + 1u] = static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
            out[4u * i + 2u] = static_cast<uint8_t>((state_[i] >> 8) & 0xffu);
            out[4u * i + 3u] = static_cast<uint8_t>(state_[i] & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void reset() noexcept {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        total_bytes_ = 0;
        buffer_len_ = 0;
        std::memset(buffer_, 0, sizeof(buffer_));
    }

    void transform(const uint8_t block[64]) noexcept {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (uint32_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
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
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8];
    uint64_t total_bytes_;
    uint8_t buffer_[64];
    size_t buffer_len_;
};

std::string to_hex(const uint8_t * bytes, size_t len) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0; i < len; ++i) {
        out[2u * i] = kHex[(bytes[i] >> 4u) & 0x0fu];
        out[2u * i + 1u] = kHex[bytes[i] & 0x0fu];
    }
    return out;
}

// ---- deterministic canonical serialization helpers -------------------------

void append_u32(std::string & out, uint32_t v) {
    for (uint32_t i = 0; i < 4u; ++i) {
        out.push_back(static_cast<char>((v >> (8u * i)) & 0xffu));
    }
}

void append_u64(std::string & out, uint64_t v) {
    for (uint32_t i = 0; i < 8u; ++i) {
        out.push_back(static_cast<char>((v >> (8u * i)) & 0xffu));
    }
}

void append_i32(std::string & out, int32_t v) {
    append_u32(out, static_cast<uint32_t>(v));
}

void append_bool(std::string & out, bool v) {
    append_u32(out, v ? 1u : 0u);
}

void append_double(std::string & out, double v) {
    static_assert(sizeof(double) == sizeof(uint64_t), "IEEE-754 binary64 required");
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64(out, bits);
}

void append_string(std::string & out, const std::string & v) {
    append_u64(out, static_cast<uint64_t>(v.size()));
    out.append(v);
}

uint32_t recommended_hops(const ControllerConfig & cfg,
                          double gap,
                          uint32_t hop,
                          uint32_t remaining) noexcept {
    if (remaining == 0u) return 0u;
    uint32_t needed = 1u;
    if (finite(gap) && gap > 0.0 && finite(cfg.risk_reduction_per_hop) &&
        cfg.risk_reduction_per_hop > 0.0) {
        const double per = cfg.risk_reduction_per_hop;
        const double span = per * static_cast<double>(remaining);
        if (!finite(span) || gap > span) {
            needed = remaining;
        } else {
            const double ratio = gap / per;
            if (!finite(ratio)) {
                needed = remaining;
            } else {
                double ce = std::ceil(ratio);
                if (!finite(ce) || ce > static_cast<double>(remaining)) {
                    needed = remaining;
                } else {
                    if (ce < 1.0) ce = 1.0;
                    needed = static_cast<uint32_t>(ce);
                }
            }
        }
    }
    const uint32_t min_needed = cfg.min_hops > hop ? cfg.min_hops - hop : 0u;
    if (needed < min_needed) needed = min_needed;
    if (needed < 1u) needed = 1u;
    if (needed > remaining) needed = remaining;
    return needed;
}

} // namespace

// ---------------------------------------------------------------------------
// Public labels / status helpers
// ---------------------------------------------------------------------------

const char * adaptive_halt_execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * adaptive_halt_claim() noexcept {
    return "CLASSICAL-CPU: deterministic scalar control; no quantum algorithm or quantum speedup; synthetic/model prototype";
}

const char * mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Calibrated: return "calibrated";
        case Mode::UncalibratedArgmax: return "uncalibrated-argmax";
        case Mode::UncalibratedEntropy: return "uncalibrated-entropy";
    }
    return "invalid";
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::Abstain: return "Abstain";
        case Status::NoDataInvalidConfig: return "NoDataInvalidConfig";
        case Status::NoDataNonFinite: return "NoDataNonFinite";
        case Status::NoDataOutOfRange: return "NoDataOutOfRange";
        case Status::NoDataVerifierAbsent: return "NoDataVerifierAbsent";
        case Status::NoDataCalibrationInsufficient: return "NoDataCalibrationInsufficient";
        case Status::NoDataNoSafeThreshold: return "NoDataNoSafeThreshold";
        case Status::NoDataInvalidHop: return "NoDataInvalidHop";
    }
    return "Unknown";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::Abstain: return "ABSTAIN:policy";
        case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Status::NoDataNonFinite: return "NODATA:non-finite-signal";
        case Status::NoDataOutOfRange: return "NODATA:signal-out-of-range";
        case Status::NoDataVerifierAbsent: return "NODATA:verifier-absent";
        case Status::NoDataCalibrationInsufficient: return "NODATA:calibration-insufficient";
        case Status::NoDataNoSafeThreshold: return "NODATA:no-safe-threshold";
        case Status::NoDataInvalidHop: return "NODATA:invalid-hop";
    }
    return "NODATA:unknown";
}

bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0;
}

const char * decision_kind_name(DecisionKind kind) noexcept {
    switch (kind) {
        case DecisionKind::Continue: return "continue";
        case DecisionKind::Halt: return "halt";
        case DecisionKind::Abstain: return "abstain";
    }
    return "invalid";
}

// ---------------------------------------------------------------------------
// Config / signal validation and raw score
// ---------------------------------------------------------------------------

const char * config_error(const ControllerConfig & c) noexcept {
    switch (c.mode) {
        case Mode::Calibrated:
        case Mode::UncalibratedArgmax:
        case Mode::UncalibratedEntropy:
            break;
        default:
            return "NODATA:invalid-mode";
    }
    if (c.min_hops < 1u || c.max_hops < c.min_hops || c.max_hops > kHardMaxHops) {
        return "NODATA:invalid-hops";
    }
    if (!finite(c.target_risk) || !(c.target_risk > 0.0 && c.target_risk < 1.0)) {
        return "NODATA:invalid-target-risk";
    }
    if (!finite(c.risk_delta) || !(c.risk_delta > 0.0 && c.risk_delta < 1.0)) {
        return "NODATA:invalid-risk-delta";
    }
    if (c.min_calibration_samples < 1u ||
        c.max_calibration_samples > kHardMaxCalibrationSamples ||
        c.min_calibration_samples > c.max_calibration_samples) {
        return "NODATA:invalid-calibration-samples";
    }
    if (c.min_accepted_samples < 1u ||
        c.min_accepted_samples > c.max_calibration_samples) {
        return "NODATA:invalid-accepted-samples";
    }
    if (!finite(c.min_calibration_coverage) ||
        c.min_calibration_coverage < 0.0 || c.min_calibration_coverage > 1.0) {
        return "NODATA:invalid-calibration-coverage";
    }
    if (!finite(c.learning_rate) || !(c.learning_rate > 0.0 && c.learning_rate <= 1.0)) {
        return "NODATA:invalid-learning-rate";
    }
    if (!finite(c.grad_clip) || !(c.grad_clip > 0.0 && c.grad_clip <= 1.0e6)) {
        return "NODATA:invalid-grad-clip";
    }
    if (!finite(c.temperature_init) || !finite(c.temperature_min) ||
        !finite(c.temperature_max) || !(c.temperature_min >= 1.0e-6) ||
        !(c.temperature_max <= 1.0e6) || c.temperature_min > c.temperature_max ||
        c.temperature_init < c.temperature_min || c.temperature_init > c.temperature_max) {
        return "NODATA:invalid-temperature-bounds";
    }
    if (!finite(c.max_temperature_step) ||
        !(c.max_temperature_step > 0.0 && c.max_temperature_step <= 1.0e6)) {
        return "NODATA:invalid-temperature-step";
    }
    if (!finite(c.bias_init) || !finite(c.bias_min) || !finite(c.bias_max) ||
        c.bias_min > c.bias_max || c.bias_init < c.bias_min || c.bias_init > c.bias_max ||
        std::fabs(c.bias_min) > 1.0e6 || std::fabs(c.bias_max) > 1.0e6) {
        return "NODATA:invalid-bias-bounds";
    }
    if (!finite(c.max_bias_step) ||
        !(c.max_bias_step > 0.0 && c.max_bias_step <= 1.0e6)) {
        return "NODATA:invalid-bias-step";
    }
    if (!finite(c.risk_reduction_per_hop) ||
        !(c.risk_reduction_per_hop > 0.0 && c.risk_reduction_per_hop <= 1.0)) {
        return "NODATA:invalid-risk-reduction";
    }
    if (!finite(c.e_lambda) || !(c.e_lambda > 0.0 && c.e_lambda <= 1.0e6) ||
        !(c.e_lambda * c.target_risk < 1.0) ||
        !finite(1.0 + c.e_lambda * (1.0 - c.target_risk)) ||
        !finite(1.0 - c.e_lambda * c.target_risk)) {
        return "NODATA:invalid-e-lambda";
    }
    if (!finite(c.e_threshold) || !(c.e_threshold > 1.0 && c.e_threshold <= 1.0e90)) {
        return "NODATA:invalid-e-threshold";
    }

    const SignalWeights & w = c.weights;
    const double ws[5] = { w.entropy, w.margin, w.flatness, w.residual, w.verifier };
    double sum = 0.0;
    for (double v : ws) {
        if (!finite(v) || v < 0.0 || v > 1.0e6) {
            return "NODATA:invalid-signal-weights";
        }
        sum += v;
    }
    if (!finite(sum) || !(sum > 0.0)) {
        return "NODATA:invalid-signal-weights";
    }
    if (!finite(w.residual_scale) || !(w.residual_scale > 0.0 && w.residual_scale <= 1.0e6)) {
        return "NODATA:invalid-residual-scale";
    }
    if (!finite(w.input_gain) || !(w.input_gain > 0.0 && w.input_gain <= 1.0e3)) {
        return "NODATA:invalid-input-gain";
    }
    return "OK";
}

bool config_valid(const ControllerConfig & cfg) noexcept {
    return std::strcmp(config_error(cfg), "OK") == 0;
}

Status validate_signals(const Signals & s) noexcept {
    if (!finite(s.entropy) || !finite(s.margin) || !finite(s.flatness) ||
        !finite(s.residual)) {
        return Status::NoDataNonFinite;
    }
    if (!s.verifier_present) {
        return Status::NoDataVerifierAbsent;
    }
    if (!finite(s.verifier)) {
        return Status::NoDataNonFinite;
    }
    if (s.entropy < 0.0 || s.entropy > 1.0 ||
        s.margin < 0.0 || s.margin > 1.0 ||
        s.flatness < 0.0 || s.flatness > 1.0 ||
        s.verifier < 0.0 || s.verifier > 1.0 ||
        s.residual < 0.0) {
        return Status::NoDataOutOfRange;
    }
    return Status::Ok;
}

double raw_signal_score(const Signals & s, const SignalWeights & w) noexcept {
    if (!finite(s.entropy) || !finite(s.margin) || !finite(s.flatness) ||
        !finite(s.residual) || !finite(s.verifier) || !s.verifier_present) {
        return 0.5;
    }
    const double e = clamp01(1.0 - s.entropy);
    const double m = clamp01(s.margin);
    const double f = clamp01(1.0 - s.flatness);
    const double r = residual_quality(s.residual, w.residual_scale);
    const double v = clamp01(s.verifier);
    const double sum = w.entropy * e + w.margin * m + w.flatness * f +
                       w.residual * r + w.verifier * v;
    const double total = w.entropy + w.margin + w.flatness + w.residual + w.verifier;
    if (!finite(sum) || !finite(total) || !(total > 0.0)) return 0.5;
    return clamp01(sum / total);
}

double raw_signal_logit(const Signals & s, const SignalWeights & w) noexcept {
    const double score = raw_signal_score(s, w);
    if (!finite(score) || !finite(w.input_gain)) return 0.0;
    const double z = w.input_gain * (score - 0.5);
    if (!finite(z)) return 0.0;
    return z;
}

// ---------------------------------------------------------------------------
// Digests
// ---------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len) {
    Sha256 ctx;
    if (data != nullptr && len > 0u) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[kSha256DigestBytes];
    ctx.final(digest);
    return to_hex(digest, sizeof(digest));
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

std::string config_sha256(const ControllerConfig & c) {
    std::string b;
    b.append("cyber_llama.adaptive_halt.config.v1");
    append_i32(b, static_cast<int32_t>(c.mode));
    append_u32(b, c.min_hops);
    append_u32(b, c.max_hops);
    append_double(b, c.target_risk);
    append_double(b, c.risk_delta);
    append_u32(b, c.min_calibration_samples);
    append_u32(b, c.min_accepted_samples);
    append_u32(b, c.max_calibration_samples);
    append_double(b, c.min_calibration_coverage);
    append_double(b, c.learning_rate);
    append_double(b, c.grad_clip);
    append_double(b, c.temperature_init);
    append_double(b, c.temperature_min);
    append_double(b, c.temperature_max);
    append_double(b, c.max_temperature_step);
    append_double(b, c.bias_init);
    append_double(b, c.bias_min);
    append_double(b, c.bias_max);
    append_double(b, c.max_bias_step);
    append_double(b, c.risk_reduction_per_hop);
    append_double(b, c.e_lambda);
    append_double(b, c.e_threshold);
    append_double(b, c.weights.entropy);
    append_double(b, c.weights.margin);
    append_double(b, c.weights.flatness);
    append_double(b, c.weights.residual);
    append_double(b, c.weights.verifier);
    append_double(b, c.weights.residual_scale);
    append_double(b, c.weights.input_gain);
    return sha256_hex(b);
}

std::string decision_sha256(const Decision & d) {
    std::string b;
    b.append("cyber_llama.adaptive_halt.decision.v1");
    append_u32(b, d.receipt_version);
    append_i32(b, static_cast<int32_t>(d.mode));
    append_i32(b, static_cast<int32_t>(d.status));
    append_i32(b, static_cast<int32_t>(d.kind));
    append_bool(b, d.accepted);
    append_bool(b, d.halted);
    append_bool(b, d.abstained);
    append_bool(b, d.risk_exceeds_target);
    append_bool(b, d.has_confidence);
    append_bool(b, d.confidence_is_calibrated);
    append_double(b, d.confidence);
    append_double(b, d.calibrated_confidence);
    append_double(b, d.raw_logit);
    append_double(b, d.risk_point);
    append_double(b, d.risk_upper);
    append_double(b, d.target_risk);
    append_double(b, d.threshold);
    append_double(b, d.temperature);
    append_double(b, d.bias);
    append_u32(b, d.calibration_samples);
    append_u64(b, d.calibration_updates);
    append_double(b, d.calibration_coverage);
    append_double(b, d.threshold_risk_upper);
    append_u32(b, d.hop);
    append_u32(b, d.min_hops);
    append_u32(b, d.max_hops);
    append_u32(b, d.hops_remaining);
    append_u32(b, d.residual_hop_budget);
    append_double(b, d.e_value);
    append_bool(b, d.e_breached);
    append_u64(b, d.e_outcomes);
    append_u64(b, d.e_errors);
    append_string(b, d.reason);
    append_string(b, d.config_sha256);
    return sha256_hex(b);
}

bool verify_decision_sha256(const Decision & d) {
    if (d.receipt_sha256.size() != 64u) return false;
    return decision_sha256(d) == d.receipt_sha256;
}

// ---------------------------------------------------------------------------
// Controller
// ---------------------------------------------------------------------------

AdaptiveHaltController::AdaptiveHaltController(ControllerConfig cfg)
        : cfg_(cfg) {
    config_error_ = adaptive_halt::config_error(cfg_);
    config_valid_ = std::strcmp(config_error_, "OK") == 0;
    config_sha256_ = adaptive_halt::config_sha256(cfg_);
    temperature_ = finite(cfg_.temperature_init) ? cfg_.temperature_init : 1.0;
    bias_ = finite(cfg_.bias_init) ? cfg_.bias_init : 0.0;
}

double AdaptiveHaltController::calibrated_probability(double raw_logit) const noexcept {
    if (!finite(raw_logit) || !finite(temperature_) || !(temperature_ > 0.0)) {
        return 0.5;
    }
    const double z = raw_logit / temperature_ + bias_;
    if (!finite(z)) return sigmoid_bounded(raw_logit > 0.0 ? 1.0 : -1.0);
    return sigmoid_bounded(z);
}

CalibrationStatus AdaptiveHaltController::observe_calibration(
        const Signals & signals, bool correct) {
    if (!config_valid_) return CalibrationStatus::InvalidConfig;
    if (cfg_.mode != Mode::Calibrated) return CalibrationStatus::IgnoredControl;
    const Status s = validate_signals(signals);
    if (s == Status::NoDataNonFinite) return CalibrationStatus::NoDataNonFinite;
    if (s == Status::NoDataOutOfRange) return CalibrationStatus::NoDataOutOfRange;
    if (s == Status::NoDataVerifierAbsent) return CalibrationStatus::NoDataVerifierAbsent;
    if (s != Status::Ok) return CalibrationStatus::InvalidConfig;

    const double raw_logit = raw_signal_logit(signals, cfg_.weights);
    if (!finite(raw_logit)) return CalibrationStatus::NoDataNonFinite;

    const double t_old = temperature_;
    const double b_old = bias_;
    const double p = calibrated_probability(raw_logit);
    const double target = correct ? 1.0 : 0.0;
    const double err = p - target;

    // Logistic-loss gradients with respect to temperature and bias, clipped
    // twice: gradient magnitude and per-update parameter movement.
    double grad_b = clamp_value(err, -cfg_.grad_clip, cfg_.grad_clip);
    double grad_t = err * (-raw_logit / (t_old * t_old));
    if (!finite(grad_t)) grad_t = 0.0;
    grad_t = clamp_value(grad_t, -cfg_.grad_clip, cfg_.grad_clip);

    double step_b = cfg_.learning_rate * grad_b;
    if (!finite(step_b)) step_b = 0.0;
    step_b = clamp_value(step_b, -cfg_.max_bias_step, cfg_.max_bias_step);
    double step_t = cfg_.learning_rate * grad_t;
    if (!finite(step_t)) step_t = 0.0;
    step_t = clamp_value(step_t, -cfg_.max_temperature_step, cfg_.max_temperature_step);

    double t_new = t_old - step_t;
    double b_new = b_old - step_b;
    if (!finite(t_new) || !finite(b_new)) {
        t_new = t_old;
        b_new = b_old;
    }
    t_new = clamp_value(t_new, cfg_.temperature_min, cfg_.temperature_max);
    b_new = clamp_value(b_new, cfg_.bias_min, cfg_.bias_max);
    if (!finite(t_new) || !finite(b_new)) {
        t_new = t_old;
        b_new = b_old;
    }
    temperature_ = t_new;
    bias_ = b_new;

    if (calibration_.size() >= static_cast<size_t>(cfg_.max_calibration_samples)) {
        calibration_.erase(calibration_.begin());
    }
    StoredSample sample;
    sample.raw_logit = raw_logit;
    sample.correct = correct;
    calibration_.push_back(sample);
    calibration_dirty_ = true;
    ++calibration_updates_;
    return CalibrationStatus::Ok;
}

void AdaptiveHaltController::recompute_calibration() {
    if (!calibration_dirty_) return;
    calibration_dirty_ = false;

    threshold_valid_ = false;
    threshold_ = 1.0;
    threshold_risk_point_ = 1.0;
    threshold_risk_upper_ = 1.0;
    calibration_coverage_ = 0.0;
    empirical_risk_at_threshold_ = 1.0;
    accepted_calibration_samples_ = 0u;
    calibration_errors_at_threshold_ = 0u;

    if (!config_valid_) return;
    const size_t n = calibration_.size();
    if (n == 0u || n < static_cast<size_t>(cfg_.min_calibration_samples)) {
        return;
    }

    struct Scored {
        double p;
        bool correct;
        uint32_t order;
    };
    std::vector<Scored> scored;
    scored.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        Scored sc;
        sc.p = calibrated_probability(calibration_[i].raw_logit);
        sc.correct = calibration_[i].correct;
        sc.order = static_cast<uint32_t>(i);
        scored.push_back(sc);
    }
    std::sort(scored.begin(), scored.end(),
              [](const Scored & a, const Scored & b) {
                  if (a.p != b.p) return a.p > b.p;
                  return a.order < b.order;
              });

    const double log_inv_delta = std::log(1.0 / cfg_.risk_delta);
    uint32_t cumulative_errors = 0u;
    uint32_t best_m = 0u;
    uint32_t best_errors = 0u;
    double best_p = 0.0;
    double best_ucb = 1.0;

    size_t i = 0u;
    while (i < n) {
        const double p_group = scored[i].p;
        size_t j = i;
        while (j < n && scored[j].p == p_group) {
            if (!scored[j].correct) ++cumulative_errors;
            ++j;
        }
        const uint32_t m = static_cast<uint32_t>(j);
        const double laplace = static_cast<double>(cumulative_errors + 1u) /
                               static_cast<double>(m + 2u);
        double slack = 1.0;
        if (finite(log_inv_delta) && log_inv_delta >= 0.0) {
            slack = std::sqrt(log_inv_delta / (2.0 * static_cast<double>(m)));
            if (!finite(slack)) slack = 1.0;
        }
        double ucb = laplace + slack;
        if (!finite(ucb) || ucb > 1.0) ucb = 1.0;
        if (ucb < 0.0) ucb = 0.0;

        const double coverage = static_cast<double>(m) / static_cast<double>(n);
        const bool coverage_ok = coverage + 1.0e-12 >= cfg_.min_calibration_coverage;
        const bool point_ok = (1.0 - p_group) <= cfg_.target_risk;
        if (m >= cfg_.min_accepted_samples && coverage_ok && point_ok &&
            ucb <= cfg_.target_risk) {
            best_m = m;
            best_errors = cumulative_errors;
            best_p = p_group;
            best_ucb = ucb;
        }
        i = j;
    }

    if (best_m > 0u) {
        threshold_valid_ = true;
        threshold_ = best_p;
        threshold_risk_point_ = 1.0 - best_p;
        threshold_risk_upper_ = best_ucb;
        accepted_calibration_samples_ = best_m;
        calibration_errors_at_threshold_ = best_errors;
        empirical_risk_at_threshold_ = static_cast<double>(best_errors) /
                                       static_cast<double>(best_m);
        calibration_coverage_ = static_cast<double>(best_m) /
                                static_cast<double>(n);
    }
}

CalibrationSnapshot AdaptiveHaltController::snapshot() {
    recompute_calibration();
    CalibrationSnapshot s;
    s.samples = static_cast<uint32_t>(calibration_.size());
    s.updates = calibration_updates_;
    s.temperature = temperature_;
    s.bias = bias_;
    s.threshold_valid = threshold_valid_;
    s.threshold = threshold_;
    s.threshold_risk_point = threshold_risk_point_;
    s.threshold_risk_upper = threshold_risk_upper_;
    s.calibration_coverage = calibration_coverage_;
    s.empirical_risk_at_threshold = empirical_risk_at_threshold_;
    s.accepted_calibration_samples = accepted_calibration_samples_;
    s.calibration_errors_at_threshold = calibration_errors_at_threshold_;
    s.e_value = e_value_;
    s.log_e_value = log_e_;
    s.e_breached = e_breached_;
    s.e_outcomes = e_outcomes_;
    s.e_errors = e_errors_;
    return s;
}

void AdaptiveHaltController::finalize_receipt(Decision & decision) const {
    decision.receipt_sha256 = decision_sha256(decision);
}

Decision AdaptiveHaltController::decide(const Signals & signals, uint32_t hop) {
    Decision d;
    d.mode = cfg_.mode;
    d.min_hops = cfg_.min_hops;
    d.max_hops = cfg_.max_hops;
    d.hop = hop;
    d.target_risk = cfg_.target_risk;
    d.config_sha256 = config_sha256_;
    d.e_value = e_value_;
    d.e_breached = e_breached_;
    d.e_outcomes = e_outcomes_;
    d.e_errors = e_errors_;

    if (!config_valid_) {
        d.status = Status::NoDataInvalidConfig;
        d.kind = DecisionKind::Abstain;
        d.abstained = true;
        d.reason = config_error_;
        finalize_receipt(d);
        return d;
    }

    if (hop == 0u || hop > cfg_.max_hops) {
        d.status = Status::NoDataInvalidHop;
        d.kind = DecisionKind::Abstain;
        d.abstained = true;
        d.reason = status_reason(d.status);
        finalize_receipt(d);
        return d;
    }
    d.hops_remaining = cfg_.max_hops - hop;

    const Status signal_status = validate_signals(signals);
    if (signal_status != Status::Ok) {
        d.status = signal_status;
        d.kind = DecisionKind::Abstain;
        d.abstained = true;
        d.reason = status_reason(signal_status);
        finalize_receipt(d);
        return d;
    }

    const double raw_logit = raw_signal_logit(signals, cfg_.weights);
    d.raw_logit = raw_logit;

    // ---- matched static uncalibrated controls -----------------------------
    if (cfg_.mode != Mode::Calibrated) {
        double conf = 0.0;
        if (cfg_.mode == Mode::UncalibratedArgmax) {
            conf = clamp01(signals.margin);
        } else {
            conf = clamp01(1.0 - signals.entropy);
        }
        d.has_confidence = true;
        d.confidence_is_calibrated = false;
        d.confidence = conf;
        d.calibrated_confidence = std::numeric_limits<double>::quiet_NaN();
        d.risk_point = std::numeric_limits<double>::quiet_NaN();
        d.risk_upper = std::numeric_limits<double>::quiet_NaN();
        d.threshold = 1.0 - cfg_.target_risk;
        const bool pass = conf >= d.threshold;
        d.risk_exceeds_target = !pass;
        if (pass) {
            d.accepted = true;
            if (hop < cfg_.min_hops) {
                d.status = Status::Ok;
                d.kind = DecisionKind::Continue;
                d.halted = false;
                d.abstained = false;
                d.residual_hop_budget = cfg_.min_hops - hop;
                d.reason = "OK:continue-min-hops";
            } else {
                d.status = Status::Ok;
                d.kind = DecisionKind::Halt;
                d.halted = true;
                d.abstained = false;
                d.residual_hop_budget = 0u;
                if (hop >= cfg_.max_hops) {
                    d.reason = "OK:halt-max-hops";
                } else if (cfg_.mode == Mode::UncalibratedArgmax) {
                    d.reason = "OK:halt-uncalibrated-argmax";
                } else {
                    d.reason = "OK:halt-uncalibrated-entropy";
                }
            }
        } else if (hop < cfg_.max_hops) {
            const double gap = d.threshold - conf;
            d.status = Status::Ok;
            d.kind = DecisionKind::Continue;
            d.accepted = false;
            d.halted = false;
            d.abstained = false;
            d.residual_hop_budget =
                recommended_hops(cfg_, gap, hop, d.hops_remaining);
            d.reason = "OK:continue-uncalibrated-low-confidence";
        } else {
            d.status = Status::Abstain;
            d.kind = DecisionKind::Abstain;
            d.accepted = false;
            d.halted = false;
            d.abstained = true;
            d.residual_hop_budget = 0u;
            d.reason = "ABSTAIN:budget-exhausted";
        }
        finalize_receipt(d);
        return d;
    }

    // ---- calibrated path ---------------------------------------------------
    const CalibrationSnapshot snap = snapshot();
    d.temperature = snap.temperature;
    d.bias = snap.bias;
    d.calibration_samples = snap.samples;
    d.calibration_updates = snap.updates;
    d.threshold = snap.threshold;
    d.calibration_coverage = snap.calibration_coverage;
    d.threshold_risk_upper = snap.threshold_risk_upper;

    if (!snap.threshold_valid) {
        if (snap.samples < cfg_.min_calibration_samples) {
            d.status = Status::NoDataCalibrationInsufficient;
        } else {
            d.status = Status::NoDataNoSafeThreshold;
        }
        d.kind = DecisionKind::Abstain;
        d.abstained = true;
        d.reason = status_reason(d.status);
        finalize_receipt(d);
        return d;
    }

    const double p = calibrated_probability(raw_logit);
    d.has_confidence = true;
    d.confidence_is_calibrated = true;
    d.confidence = p;
    d.calibrated_confidence = p;
    d.risk_point = clamp01(1.0 - p);
    d.risk_upper = d.risk_point > snap.threshold_risk_upper
                       ? d.risk_point
                       : snap.threshold_risk_upper;

    if (e_breached_) {
        d.status = Status::Abstain;
        d.kind = DecisionKind::Abstain;
        d.accepted = false;
        d.halted = false;
        d.abstained = true;
        d.risk_exceeds_target = d.risk_upper > cfg_.target_risk;
        d.residual_hop_budget = 0u;
        d.reason = "ABSTAIN:e-process-risk";
        finalize_receipt(d);
        return d;
    }

    const bool risk_exceeds =
        (d.risk_point > cfg_.target_risk) || (d.risk_upper > cfg_.target_risk);
    const bool below_threshold = p < snap.threshold;
    d.risk_exceeds_target = risk_exceeds;

    if (risk_exceeds || below_threshold) {
        d.accepted = false;
        if (hop < cfg_.max_hops) {
            const double gap = risk_exceeds
                                   ? std::max(0.0, d.risk_upper - cfg_.target_risk)
                                   : 0.0;
            d.status = Status::Ok;
            d.kind = DecisionKind::Continue;
            d.halted = false;
            d.abstained = false;
            d.residual_hop_budget =
                recommended_hops(cfg_, gap, hop, d.hops_remaining);
            d.reason = risk_exceeds ? "OK:continue-residual-budget"
                                    : "OK:continue-below-threshold";
        } else {
            d.status = Status::Abstain;
            d.kind = DecisionKind::Abstain;
            d.halted = false;
            d.abstained = true;
            d.residual_hop_budget = 0u;
            d.reason = risk_exceeds ? "ABSTAIN:calibrated-risk"
                                    : "ABSTAIN:below-threshold";
        }
        finalize_receipt(d);
        return d;
    }

    d.accepted = true;
    d.risk_exceeds_target = false;
    if (hop < cfg_.min_hops) {
        d.status = Status::Ok;
        d.kind = DecisionKind::Continue;
        d.halted = false;
        d.abstained = false;
        d.residual_hop_budget = cfg_.min_hops - hop;
        d.reason = "OK:continue-min-hops";
    } else {
        d.status = Status::Ok;
        d.kind = DecisionKind::Halt;
        d.halted = true;
        d.abstained = false;
        d.residual_hop_budget = 0u;
        d.reason = (hop >= cfg_.max_hops) ? "OK:halt-max-hops"
                                           : "OK:halt-calibrated";
    }
    finalize_receipt(d);
    return d;
}

void AdaptiveHaltController::update_e_process(bool correct) noexcept {
    const double alpha = cfg_.target_risk;
    const double lambda = cfg_.e_lambda;
    const double factor = correct ? (1.0 - lambda * alpha)
                                  : (1.0 + lambda * (1.0 - alpha));
    if (!finite(factor) || !(factor > 0.0)) {
        // Fail closed: a degenerate factor breaches the monitor.
        e_breached_ = true;
        log_e_ = kMaxLogE;
        e_value_ = std::exp(kMaxLogE);
        ++e_outcomes_;
        if (!correct) ++e_errors_;
        return;
    }
    log_e_ += std::log(factor);
    if (!finite(log_e_)) log_e_ = kMaxLogE;
    if (log_e_ > kMaxLogE) log_e_ = kMaxLogE;
    if (log_e_ < kMinLogE) log_e_ = kMinLogE;
    e_value_ = std::exp(log_e_);
    if (!finite(e_value_)) {
        e_value_ = std::exp(kMaxLogE);
        log_e_ = kMaxLogE;
        e_breached_ = true;
    }
    ++e_outcomes_;
    if (!correct) ++e_errors_;
    if (e_value_ >= cfg_.e_threshold) {
        e_breached_ = true;
    }
}

OutcomeStatus AdaptiveHaltController::record_outcome_impl(bool accepted, bool correct) {
    if (!config_valid_) return OutcomeStatus::InvalidConfig;
    if (cfg_.mode != Mode::Calibrated) return OutcomeStatus::IgnoredControl;
    if (!accepted) return OutcomeStatus::IgnoredNotAccepted;
    update_e_process(correct);
    return OutcomeStatus::Ok;
}

OutcomeStatus AdaptiveHaltController::record_outcome(
        const Decision & decision, bool correct) {
    if (!config_valid_) return OutcomeStatus::InvalidConfig;
    if (decision.receipt_version != kReceiptVersion ||
        decision.mode != cfg_.mode ||
        decision.config_sha256 != config_sha256_ ||
        !verify_decision_sha256(decision)) {
        return OutcomeStatus::InvalidDecision;
    }
    return record_outcome_impl(decision.accepted, correct);
}

void AdaptiveHaltController::reset_risk_monitor() noexcept {
    log_e_ = 0.0;
    e_value_ = 1.0;
    e_breached_ = false;
    e_outcomes_ = 0u;
    e_errors_ = 0u;
}

} // namespace adaptive_halt
} // namespace cyber_llama
