// Clean-room deterministic calibrated layer-skip / early-exit controller
// prototype (R219). Classical CPU scalar logic only; no quantum algorithm, no
// runtime RNG, no wall-clock dependence. See layer_skip.hpp for the contract.

#include "cyber_llama/layer_skip.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <utility>

namespace cyber_llama {
namespace layer_skip {

namespace {

constexpr double kProbEps = 1.0e-6;
constexpr double kFracEps = 1.0e-9;

bool finite(double v) noexcept {
    return std::isfinite(v);
}

double clampd(double v, double lo, double hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

uint64_t double_bits(double v) noexcept {
    if (std::isnan(v)) {
        return 0x7ff8000000000000ULL; // canonical quiet NaN
    }
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

void append_u8(std::string & out, uint8_t v) {
    out.push_back(static_cast<char>(v));
}

void append_u32(std::string & out, uint32_t v) {
    for (unsigned i = 0; i < 4u; ++i) {
        append_u8(out, static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
    }
}

void append_u64(std::string & out, uint64_t v) {
    for (unsigned i = 0; i < 8u; ++i) {
        append_u8(out, static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
    }
}

void append_i32(std::string & out, int32_t v) {
    append_u32(out, static_cast<uint32_t>(v));
}

void append_bool(std::string & out, bool v) {
    append_u8(out, v ? 1u : 0u);
}

void append_double(std::string & out, double v) {
    append_u64(out, double_bits(v));
}

void append_string(std::string & out, const std::string & s) {
    append_u64(out, static_cast<uint64_t>(s.size()));
    out.append(s);
}

void append_signals(std::string & out, const Signals & s) {
    append_double(out, s.hidden_norm);
    append_bool(out, s.hidden_norm_present);
    append_double(out, s.residual);
    append_bool(out, s.residual_present);
    append_double(out, s.entropy);
    append_bool(out, s.entropy_present);
    append_double(out, s.margin);
    append_bool(out, s.margin_present);
    append_double(out, s.verifier);
    append_bool(out, s.verifier_present);
    append_double(out, s.calibration);
    append_bool(out, s.calibration_present);
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        total_ = 0;
        used_ = 0;
    }

    void update(const uint8_t * data, size_t len) noexcept {
        if (data == nullptr || len == 0) return;
        total_ += static_cast<uint64_t>(len);
        size_t off = 0;
        if (used_ > 0) {
            const size_t take = std::min(len, 64u - used_);
            std::memcpy(block_ + used_, data, take);
            used_ += take;
            off += take;
            if (used_ == 64u) {
                transform(block_);
                used_ = 0;
            }
        }
        while (off + 64u <= len) {
            transform(data + off);
            off += 64u;
        }
        if (off < len) {
            const size_t rem = len - off;
            std::memcpy(block_, data + off, rem);
            used_ = rem;
        }
    }

    void finish(uint8_t out[32]) noexcept {
        const uint64_t bit_len = total_ * 8u;
        block_[used_++] = 0x80u;
        if (used_ > 56u) {
            while (used_ < 64u) block_[used_++] = 0u;
            transform(block_);
            used_ = 0;
        }
        while (used_ < 56u) block_[used_++] = 0u;
        for (unsigned i = 0; i < 8u; ++i) {
            block_[56u + i] = static_cast<uint8_t>((bit_len >> (56u - 8u * i)) & 0xffu);
        }
        transform(block_);
        used_ = 0;
        for (unsigned i = 0; i < 8u; ++i) {
            out[4u * i] = static_cast<uint8_t>((h_[i] >> 24) & 0xffu);
            out[4u * i + 1u] = static_cast<uint8_t>((h_[i] >> 16) & 0xffu);
            out[4u * i + 2u] = static_cast<uint8_t>((h_[i] >> 8) & 0xffu);
            out[4u * i + 3u] = static_cast<uint8_t>(h_[i] & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, unsigned n) noexcept {
        return (x >> n) | (x << (32u - n));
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (unsigned i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (unsigned i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7) ^ rotr(w[i - 15u], 18) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = rotr(w[i - 2u], 17) ^ rotr(w[i - 2u], 19) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (unsigned i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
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
    uint64_t total_ = 0;
    uint8_t block_[64];
    size_t used_ = 0;
};

std::string sha256_bytes(const std::string & bytes) {
    Sha256 ctx;
    ctx.update(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
    uint8_t digest[32];
    ctx.finish(digest);
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[2u * i] = hex[digest[i] >> 4];
        out[2u * i + 1u] = hex[digest[i] & 0x0fu];
    }
    return out;
}

} // namespace

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * claim_notice() noexcept {
    return "SYNTHETIC PROTOTYPE; CLASSICAL-CPU; no quantum algorithm or no quantum speedup claim";
}

const char * policy_name(Policy policy) noexcept {
    switch (policy) {
        case Policy::Adaptive: return "adaptive";
        case Policy::NoSkip: return "no-skip";
        case Policy::FixedSkip: return "fixed-skip";
        case Policy::RandomSkip: return "random-skip";
    }
    return "unknown";
}

bool policy_is_control(Policy policy) noexcept {
    return policy == Policy::NoSkip || policy == Policy::FixedSkip ||
           policy == Policy::RandomSkip;
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::NodataInvalidConfig: return "nodata-invalid-config";
        case Status::NodataMissingSignal: return "nodata-missing-signal";
        case Status::NodataNonFinite: return "nodata-non-finite";
        case Status::NodataOutOfRange: return "nodata-out-of-range";
        case Status::NodataInvalidContext: return "nodata-invalid-context";
        case Status::NodataInvalidLayerOrder: return "nodata-invalid-layer-order";
        case Status::NodataCalibrationInsufficient: return "nodata-calibration-insufficient";
        case Status::NodataCalibrationUncertified: return "nodata-calibration-uncertified";
        case Status::RedBudgetExhausted: return "red-budget-exhausted";
        case Status::RedSkipCapExceeded: return "red-skip-cap-exceeded";
        case Status::RedTamperDetected: return "red-tamper-detected";
        case Status::RedCriticalViolation: return "red-critical-violation";
    }
    return "unknown";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::NodataInvalidConfig: return "NODATA:invalid-config";
        case Status::NodataMissingSignal: return "NODATA:missing-signal";
        case Status::NodataNonFinite: return "NODATA:non-finite-signal";
        case Status::NodataOutOfRange: return "NODATA:signal-out-of-range";
        case Status::NodataInvalidContext: return "NODATA:invalid-context";
        case Status::NodataInvalidLayerOrder: return "NODATA:invalid-layer-order";
        case Status::NodataCalibrationInsufficient: return "NODATA:calibration-insufficient";
        case Status::NodataCalibrationUncertified: return "NODATA:calibration-uncertified";
        case Status::RedBudgetExhausted: return "RED:skip-budget-exhausted";
        case Status::RedSkipCapExceeded: return "RED:skip-cap-exceeded";
        case Status::RedTamperDetected: return "RED:tamper";
        case Status::RedCriticalViolation: return "RED:critical-layer-violation";
    }
    return "NODATA:unknown";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }
bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0 &&
           status != Status::RedBudgetExhausted &&
           status != Status::RedSkipCapExceeded &&
           status != Status::RedTamperDetected &&
           status != Status::RedCriticalViolation;
}
bool status_is_red(Status status) noexcept {
    return status == Status::RedBudgetExhausted ||
           status == Status::RedSkipCapExceeded ||
           status == Status::RedTamperDetected ||
           status == Status::RedCriticalViolation;
}

const char * action_name(Action action) noexcept {
    switch (action) {
        case Action::ExecuteLayer: return "execute-layer";
        case Action::SkipLayer: return "skip-layer";
        case Action::EarlyExit: return "early-exit";
    }
    return "unknown";
}

const char * calibration_status_reason(CalibrationStatus status) noexcept {
    switch (status) {
        case CalibrationStatus::Ok: return "OK";
        case CalibrationStatus::InvalidConfig: return "NODATA:invalid-config";
        case CalibrationStatus::MissingSignal: return "NODATA:missing-signal";
        case CalibrationStatus::NonFinite: return "NODATA:non-finite-signal";
        case CalibrationStatus::OutOfRange: return "NODATA:signal-out-of-range";
    }
    return "NODATA:unknown";
}

const char * config_error(const ControllerConfig & cfg) noexcept {
    if (cfg.policy != Policy::Adaptive && cfg.policy != Policy::NoSkip &&
        cfg.policy != Policy::FixedSkip && cfg.policy != Policy::RandomSkip) {
        return "NODATA:invalid-policy";
    }
    if (!finite(cfg.max_skip_risk) || cfg.max_skip_risk <= 0.0 || cfg.max_skip_risk >= 1.0) {
        return "NODATA:invalid-skip-risk";
    }
    if (!finite(cfg.min_skip_confidence) || cfg.min_skip_confidence <= 0.0 ||
        cfg.min_skip_confidence > 1.0) {
        return "NODATA:invalid-min-confidence";
    }
    if (!finite(cfg.risk_hysteresis) || cfg.risk_hysteresis < 0.0 ||
        cfg.risk_hysteresis > 0.5) {
        return "NODATA:invalid-hysteresis";
    }
    {
        const double enter = cfg.max_skip_risk - 0.5 * cfg.risk_hysteresis;
        const double stay = cfg.max_skip_risk + 0.5 * cfg.risk_hysteresis;
        if (!finite(enter) || !finite(stay) || enter <= 0.0 || stay > 1.0) {
            return "NODATA:invalid-hysteresis-bounds";
        }
    }
    if (!finite(cfg.calibration_learning_rate) || cfg.calibration_learning_rate <= 0.0 ||
        cfg.calibration_learning_rate > 0.5) {
        return "NODATA:invalid-calibration-learning-rate";
    }
    if (!finite(cfg.calibration_grad_clip) || cfg.calibration_grad_clip <= 0.0) {
        return "NODATA:invalid-calibration-grad-clip";
    }
    if (!finite(cfg.calibration_slope_init) || !finite(cfg.calibration_slope_min) ||
        !finite(cfg.calibration_slope_max) || cfg.calibration_slope_min <= 0.0 ||
        cfg.calibration_slope_min >= cfg.calibration_slope_max ||
        cfg.calibration_slope_init < cfg.calibration_slope_min ||
        cfg.calibration_slope_init > cfg.calibration_slope_max) {
        return "NODATA:invalid-calibration-slope";
    }
    if (!finite(cfg.calibration_max_slope_step) || cfg.calibration_max_slope_step <= 0.0) {
        return "NODATA:invalid-calibration-slope-step";
    }
    if (!finite(cfg.calibration_bias_init) || !finite(cfg.calibration_bias_min) ||
        !finite(cfg.calibration_bias_max) || cfg.calibration_bias_min >= cfg.calibration_bias_max ||
        cfg.calibration_bias_init < cfg.calibration_bias_min ||
        cfg.calibration_bias_init > cfg.calibration_bias_max) {
        return "NODATA:invalid-calibration-bias";
    }
    if (!finite(cfg.calibration_max_bias_step) || cfg.calibration_max_bias_step <= 0.0) {
        return "NODATA:invalid-calibration-bias-step";
    }
    if (cfg.min_calibration_samples == 0u ||
        cfg.max_calibration_samples == 0u ||
        cfg.max_calibration_samples > kHardMaxCalibrationSamples ||
        cfg.min_calibration_samples > cfg.max_calibration_samples) {
        return "NODATA:invalid-calibration-samples";
    }
    if (cfg.min_accepted_calibration_samples == 0u ||
        cfg.min_accepted_calibration_samples > cfg.max_calibration_samples) {
        return "NODATA:invalid-accepted-calibration-samples";
    }
    if (!finite(cfg.min_calibration_coverage) || cfg.min_calibration_coverage <= 0.0 ||
        cfg.min_calibration_coverage > 1.0) {
        return "NODATA:invalid-calibration-coverage";
    }
    if (!finite(cfg.calibration_risk_delta) || cfg.calibration_risk_delta <= 0.0 ||
        cfg.calibration_risk_delta >= 1.0) {
        return "NODATA:invalid-calibration-risk-delta";
    }
    if (cfg.max_skips_per_token == 0u || cfg.max_skips_per_token > kHardMaxSkips) {
        return "NODATA:invalid-skip-budget";
    }
    if (cfg.max_consecutive_skips == 0u || cfg.max_consecutive_skips > kHardMaxSkips) {
        return "NODATA:invalid-consecutive-cap";
    }
    if (cfg.skip_cooldown_layers > kHardMaxLayers) {
        return "NODATA:invalid-cooldown";
    }
    if (!finite(cfg.max_skip_fraction) || cfg.max_skip_fraction <= 0.0 ||
        cfg.max_skip_fraction > 1.0) {
        return "NODATA:invalid-skip-fraction";
    }
    if (cfg.max_tracked_tokens == 0u || cfg.max_tracked_tokens > kHardMaxTrackedTokens) {
        return "NODATA:invalid-max-tokens";
    }
    if (!finite(cfg.early_exit_max_risk) || cfg.early_exit_max_risk <= 0.0 ||
        cfg.early_exit_max_risk > cfg.max_skip_risk) {
        return "NODATA:invalid-early-exit-risk";
    }
    if (!finite(cfg.early_exit_min_confidence) || cfg.early_exit_min_confidence <= 0.0 ||
        cfg.early_exit_min_confidence > 1.0) {
        return "NODATA:invalid-early-exit-confidence";
    }
    if (cfg.early_exit_min_remaining_layers == 0u ||
        cfg.early_exit_min_remaining_layers > kHardMaxLayers) {
        return "NODATA:invalid-early-exit-remaining";
    }
    if (cfg.critical_layers.size() > kHardMaxLayerSets ||
        cfg.fixed_skip_layers.size() > kHardMaxLayerSets) {
        return "NODATA:invalid-layer-set-size";
    }
    {
        std::vector<uint8_t> seen(kHardMaxLayers, 0u);
        for (size_t i = 0; i < cfg.critical_layers.size(); ++i) {
            const uint32_t layer = cfg.critical_layers[i];
            if (layer >= kHardMaxLayers) return "NODATA:invalid-critical-layer";
            if (seen[layer] != 0u) return "NODATA:duplicate-critical-layer";
            seen[layer] = 1u;
        }
        std::fill(seen.begin(), seen.end(), 0u);
        for (size_t i = 0; i < cfg.fixed_skip_layers.size(); ++i) {
            const uint32_t layer = cfg.fixed_skip_layers[i];
            if (layer >= kHardMaxLayers) return "NODATA:invalid-fixed-skip-layer";
            if (seen[layer] != 0u) return "NODATA:duplicate-fixed-skip-layer";
            seen[layer] = 1u;
        }
    }
    if (!finite(cfg.random_skip_probability) || cfg.random_skip_probability <= 0.0 ||
        cfg.random_skip_probability > 1.0) {
        return "NODATA:invalid-random-skip-probability";
    }
    {
        const SignalWeights & w = cfg.weights;
        if (!finite(w.hidden_norm) || !finite(w.residual) || !finite(w.entropy) ||
            !finite(w.margin) || !finite(w.verifier) || !finite(w.calibration) ||
            w.hidden_norm < 0.0 || w.residual < 0.0 || w.entropy < 0.0 ||
            w.margin < 0.0 || w.verifier < 0.0 || w.calibration < 0.0) {
            return "NODATA:invalid-signal-weights";
        }
        const double sum = w.hidden_norm + w.residual + w.entropy + w.margin +
                           w.verifier + w.calibration;
        if (!finite(sum) || sum <= 0.0) {
            return "NODATA:invalid-signal-weights";
        }
        if (!finite(w.norm_reference) || w.norm_reference < 0.0 ||
            !finite(w.norm_scale) || w.norm_scale <= 0.0 ||
            !finite(w.residual_scale) || w.residual_scale <= 0.0) {
            return "NODATA:invalid-signal-scales";
        }
    }
    return "OK";
}

bool config_valid(const ControllerConfig & cfg) noexcept {
    return std::strcmp(config_error(cfg), "OK") == 0;
}

Status validate_signals(const Signals & s) noexcept {
    if (!s.hidden_norm_present || !s.residual_present || !s.entropy_present ||
        !s.margin_present || !s.verifier_present || !s.calibration_present) {
        return Status::NodataMissingSignal;
    }
    if (!finite(s.hidden_norm) || !finite(s.residual) || !finite(s.entropy) ||
        !finite(s.margin) || !finite(s.verifier) || !finite(s.calibration)) {
        return Status::NodataNonFinite;
    }
    if (s.hidden_norm < 0.0 || s.residual < 0.0 ||
        s.entropy < 0.0 || s.entropy > 1.0 ||
        s.margin < 0.0 || s.margin > 1.0 ||
        s.verifier < 0.0 || s.verifier > 1.0 ||
        s.calibration < 0.0 || s.calibration > 1.0) {
        return Status::NodataOutOfRange;
    }
    return Status::Ok;
}

double evidence_score(const Signals & s, const SignalWeights & w) noexcept {
    if (!finite(s.hidden_norm) || !finite(s.residual) || !finite(s.entropy) ||
        !finite(s.margin) || !finite(s.verifier) || !finite(s.calibration) ||
        !finite(w.hidden_norm) || !finite(w.residual) || !finite(w.entropy) ||
        !finite(w.margin) || !finite(w.verifier) || !finite(w.calibration) ||
        !finite(w.norm_reference) || !finite(w.norm_scale) || w.norm_scale <= 0.0 ||
        !finite(w.residual_scale) || w.residual_scale <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double total = w.hidden_norm + w.residual + w.entropy + w.margin +
                         w.verifier + w.calibration;
    if (!finite(total) || total <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double norm_ev = std::exp(-std::fabs(s.hidden_norm - w.norm_reference) / w.norm_scale);
    const double res_ev = 1.0 / (1.0 + std::max(0.0, s.residual) / w.residual_scale);
    const double ent_ev = 1.0 - clampd(s.entropy, 0.0, 1.0);
    const double mar_ev = clampd(s.margin, 0.0, 1.0);
    const double ver_ev = clampd(s.verifier, 0.0, 1.0);
    const double cal_ev = clampd(s.calibration, 0.0, 1.0);
    const double sum = w.hidden_norm * norm_ev + w.residual * res_ev +
                       w.entropy * ent_ev + w.margin * mar_ev +
                       w.verifier * ver_ev + w.calibration * cal_ev;
    if (!finite(sum)) return std::numeric_limits<double>::quiet_NaN();
    return clampd(sum / total, 0.0, 1.0);
}

double calibrated_logit(double evidence, double slope, double bias) noexcept {
    if (!finite(evidence) || !finite(slope) || !finite(bias)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double out = slope * (evidence - 0.5) + bias;
    return finite(out) ? out : std::numeric_limits<double>::quiet_NaN();
}

double sigmoid_clamped(double logit) noexcept {
    if (!finite(logit)) return std::numeric_limits<double>::quiet_NaN();
    double p = 0.0;
    if (logit >= 0.0) {
        const double e = std::exp(-std::min(logit, 60.0));
        p = 1.0 / (1.0 + e);
    } else {
        const double e = std::exp(std::max(logit, -60.0));
        p = e / (1.0 + e);
    }
    return clampd(p, kProbEps, 1.0 - kProbEps);
}

std::string sha256_hex(const void * data, size_t len) {
    Sha256 ctx;
    if (data != nullptr && len > 0u) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[32];
    ctx.finish(digest);
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[2u * i] = hex[digest[i] >> 4];
        out[2u * i + 1u] = hex[digest[i] & 0x0fu];
    }
    return out;
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

std::string config_sha256(const ControllerConfig & c) {
    std::string b;
    append_u32(b, kReceiptVersion);
    append_u8(b, static_cast<uint8_t>(c.policy));
    append_double(b, c.max_skip_risk);
    append_double(b, c.min_skip_confidence);
    append_double(b, c.risk_hysteresis);
    append_bool(b, c.require_certified_calibration);
    append_double(b, c.calibration_learning_rate);
    append_double(b, c.calibration_grad_clip);
    append_double(b, c.calibration_slope_init);
    append_double(b, c.calibration_slope_min);
    append_double(b, c.calibration_slope_max);
    append_double(b, c.calibration_max_slope_step);
    append_double(b, c.calibration_bias_init);
    append_double(b, c.calibration_bias_min);
    append_double(b, c.calibration_bias_max);
    append_double(b, c.calibration_max_bias_step);
    append_u32(b, c.min_calibration_samples);
    append_u32(b, c.min_accepted_calibration_samples);
    append_u32(b, c.max_calibration_samples);
    append_double(b, c.min_calibration_coverage);
    append_double(b, c.calibration_risk_delta);
    append_u32(b, c.max_skips_per_token);
    append_u32(b, c.max_consecutive_skips);
    append_u32(b, c.skip_cooldown_layers);
    append_double(b, c.max_skip_fraction);
    append_u32(b, c.max_tracked_tokens);
    append_bool(b, c.enable_early_exit);
    append_double(b, c.early_exit_max_risk);
    append_double(b, c.early_exit_min_confidence);
    append_u32(b, c.early_exit_min_remaining_layers);
    append_u64(b, static_cast<uint64_t>(c.critical_layers.size()));
    for (size_t i = 0; i < c.critical_layers.size(); ++i) {
        append_u32(b, c.critical_layers[i]);
    }
    append_u64(b, static_cast<uint64_t>(c.fixed_skip_layers.size()));
    for (size_t i = 0; i < c.fixed_skip_layers.size(); ++i) {
        append_u32(b, c.fixed_skip_layers[i]);
    }
    append_u64(b, c.random_skip_seed);
    append_double(b, c.random_skip_probability);
    const SignalWeights & w = c.weights;
    append_double(b, w.hidden_norm);
    append_double(b, w.residual);
    append_double(b, w.entropy);
    append_double(b, w.margin);
    append_double(b, w.verifier);
    append_double(b, w.calibration);
    append_double(b, w.norm_reference);
    append_double(b, w.norm_scale);
    append_double(b, w.residual_scale);
    return sha256_bytes(b);
}

std::string step_sha256(const StepContext & context, const Signals & signals) {
    std::string b;
    append_u32(b, kReceiptVersion);
    append_u64(b, context.token_id);
    append_u32(b, context.layer);
    append_u32(b, context.layer_count);
    append_bool(b, context.token_pinned);
    append_bool(b, context.layer_critical);
    append_signals(b, signals);
    return sha256_bytes(b);
}

std::string decision_sha256(const Decision & d) {
    std::string b;
    append_u32(b, d.receipt_version);
    append_string(b, d.execution_class);
    append_i32(b, static_cast<int32_t>(d.status));
    append_string(b, d.reason);
    append_u8(b, static_cast<uint8_t>(d.policy));
    append_u8(b, static_cast<uint8_t>(d.action));
    append_u64(b, d.token_id);
    append_u32(b, d.layer);
    append_u32(b, d.layer_count);
    append_bool(b, d.token_pinned);
    append_bool(b, d.layer_critical);
    append_bool(b, d.skipped);
    append_bool(b, d.early_exited);
    append_bool(b, d.fallback_full_compute);
    append_bool(b, d.calibration_certified);
    append_u32(b, d.calibration_samples);
    append_u32(b, d.calibration_accepted_samples);
    append_u32(b, d.calibration_errors_at_threshold);
    append_double(b, d.evidence);
    append_double(b, d.calibrated_risk);
    append_double(b, d.calibrated_confidence);
    append_double(b, d.empirical_risk);
    append_double(b, d.risk_upper);
    append_double(b, d.max_skip_risk);
    append_double(b, d.enter_risk_threshold);
    append_double(b, d.stay_risk_threshold);
    append_double(b, d.min_skip_confidence);
    append_u32(b, d.skips_used);
    append_u32(b, d.skips_remaining);
    append_u32(b, d.layer_skip_cap);
    append_u32(b, d.consecutive_skips);
    append_u32(b, d.cooldown_remaining);
    append_string(b, d.input_sha256);
    append_string(b, d.config_sha256);
    return sha256_bytes(b);
}

Status verify_decision(const Decision & decision) noexcept {
    if (decision.receipt_sha256.size() != 64u) return Status::RedTamperDetected;
    try {
        return decision_sha256(decision) == decision.receipt_sha256
                   ? Status::Ok
                   : Status::RedTamperDetected;
    } catch (...) {
        return Status::RedTamperDetected;
    }
}

bool verify_decision_sha256(const Decision & decision) noexcept {
    return verify_decision(decision) == Status::Ok;
}

LayerSkipController::LayerSkipController(ControllerConfig cfg)
    : cfg_(std::move(cfg)) {
    config_error_ = layer_skip::config_error(cfg_);
    config_valid_ = std::strcmp(config_error_, "OK") == 0;
    config_sha256_ = layer_skip::config_sha256(cfg_);
    slope_ = cfg_.calibration_slope_init;
    bias_ = cfg_.calibration_bias_init;
}

CalibrationStatus LayerSkipController::observe_calibration(const Signals & signals,
                                                           bool correct) {
    if (!config_valid_) return CalibrationStatus::InvalidConfig;
    const Status vs = validate_signals(signals);
    if (vs == Status::NodataMissingSignal) return CalibrationStatus::MissingSignal;
    if (vs == Status::NodataNonFinite) return CalibrationStatus::NonFinite;
    if (vs == Status::NodataOutOfRange) return CalibrationStatus::OutOfRange;
    if (vs != Status::Ok) return CalibrationStatus::NonFinite;
    const double ev = evidence_score(signals, cfg_.weights);
    if (!finite(ev)) return CalibrationStatus::NonFinite;
    const double logit = calibrated_logit(ev, slope_, bias_);
    const double p = sigmoid_clamped(logit);
    if (!finite(p)) return CalibrationStatus::NonFinite;
    double err = p - (correct ? 1.0 : 0.0);
    err = clampd(err, -cfg_.calibration_grad_clip, cfg_.calibration_grad_clip);
    const double step_slope = clampd(cfg_.calibration_learning_rate * err * (ev - 0.5),
                                     -cfg_.calibration_max_slope_step,
                                     cfg_.calibration_max_slope_step);
    const double step_bias = clampd(cfg_.calibration_learning_rate * err,
                                    -cfg_.calibration_max_bias_step,
                                    cfg_.calibration_max_bias_step);
    slope_ = clampd(slope_ - step_slope, cfg_.calibration_slope_min,
                    cfg_.calibration_slope_max);
    bias_ = clampd(bias_ - step_bias, cfg_.calibration_bias_min,
                   cfg_.calibration_bias_max);
    ++calibration_updates_;
    CalibrationSample sample;
    sample.evidence = ev;
    sample.correct = correct;
    calibration_.push_back(sample);
    if (calibration_.size() > cfg_.max_calibration_samples) {
        calibration_.erase(calibration_.begin());
    }
    calibration_dirty_ = true;
    has_calibration_cache_ = false;
    return CalibrationStatus::Ok;
}

void LayerSkipController::recompute_calibration() {
    const double enter = cfg_.max_skip_risk - 0.5 * cfg_.risk_hysteresis;
    uint32_t accepted = 0;
    uint32_t errors = 0;
    for (size_t i = 0; i < calibration_.size(); ++i) {
        const double logit = calibrated_logit(calibration_[i].evidence, slope_, bias_);
        const double p = sigmoid_clamped(logit);
        if (!finite(p)) continue;
        const double risk = 1.0 - p;
        if (risk <= enter) {
            ++accepted;
            if (!calibration_[i].correct) ++errors;
        }
    }
    accepted_samples_ = accepted;
    errors_at_threshold_ = errors;
    const uint32_t samples = static_cast<uint32_t>(calibration_.size());
    empirical_risk_ = accepted > 0u ? static_cast<double>(errors) / accepted : 1.0;
    coverage_ = samples > 0u ? static_cast<double>(accepted) / samples : 0.0;
    if (accepted > 0u) {
        const double laplace = (static_cast<double>(errors) + 1.0) /
                               (static_cast<double>(accepted) + 2.0);
        const double slack = std::sqrt(std::log(1.0 / cfg_.calibration_risk_delta) /
                                       (2.0 * static_cast<double>(accepted)));
        risk_upper_ = clampd(laplace + slack, 0.0, 1.0);
    } else {
        risk_upper_ = 1.0;
    }
    certified_ = samples >= cfg_.min_calibration_samples &&
                 accepted >= cfg_.min_accepted_calibration_samples &&
                 coverage_ >= cfg_.min_calibration_coverage &&
                 risk_upper_ <= cfg_.max_skip_risk;
    calibration_dirty_ = false;
    has_calibration_cache_ = true;
}

void LayerSkipController::ensure_calibration() {
    if (calibration_dirty_ || !has_calibration_cache_) recompute_calibration();
}

CalibrationSnapshot LayerSkipController::calibration_snapshot() {
    ensure_calibration();
    CalibrationSnapshot s;
    s.samples = static_cast<uint32_t>(calibration_.size());
    s.updates = calibration_updates_;
    s.accepted_samples = accepted_samples_;
    s.errors_at_threshold = errors_at_threshold_;
    s.min_samples_required = cfg_.min_calibration_samples;
    s.min_accepted_required = cfg_.min_accepted_calibration_samples;
    s.slope = slope_;
    s.bias = bias_;
    s.empirical_risk_at_threshold = empirical_risk_;
    s.risk_upper = risk_upper_;
    s.calibration_coverage = coverage_;
    s.certified = certified_;
    return s;
}

void LayerSkipController::reset_calibration() noexcept {
    calibration_.clear();
    slope_ = cfg_.calibration_slope_init;
    bias_ = cfg_.calibration_bias_init;
    calibration_updates_ = 0;
    calibration_dirty_ = true;
    has_calibration_cache_ = false;
    accepted_samples_ = 0;
    errors_at_threshold_ = 0;
    empirical_risk_ = 1.0;
    risk_upper_ = 1.0;
    coverage_ = 0.0;
    certified_ = false;
}

void LayerSkipController::reset_runtime_state() noexcept {
    tokens_.clear();
    seq_ = 0;
}

uint32_t LayerSkipController::layer_skip_cap(uint32_t layer_count) const noexcept {
    if (layer_count == 0u) return 0u;
    const double raw = cfg_.max_skip_fraction * static_cast<double>(layer_count) + kFracEps;
    double floored = std::floor(raw);
    if (!finite(floored) || floored <= 0.0) return 0u;
    if (floored >= static_cast<double>(layer_count)) return layer_count;
    return static_cast<uint32_t>(floored);
}

bool LayerSkipController::critical_in_tail(uint32_t layer, uint32_t layer_count) const noexcept {
    for (size_t i = 0; i < cfg_.critical_layers.size(); ++i) {
        const uint32_t cl = cfg_.critical_layers[i];
        if (cl >= layer && cl < layer_count) return true;
    }
    return false;
}

bool LayerSkipController::fixed_skip_contains(uint32_t layer) const noexcept {
    for (size_t i = 0; i < cfg_.fixed_skip_layers.size(); ++i) {
        if (cfg_.fixed_skip_layers[i] == layer) return true;
    }
    return false;
}

bool LayerSkipController::random_skip_wants(uint64_t token_id, uint32_t layer) const noexcept {
    uint64_t h = cfg_.random_skip_seed;
    h ^= splitmix64(token_id + 0x9e3779b97f4a7c15ULL);
    h ^= splitmix64(static_cast<uint64_t>(layer) + 0xbf58476d1ce4e5b9ULL);
    const uint64_t mixed = splitmix64(h);
    const double u = static_cast<double>(mixed >> 11) * (1.0 / 9007199254740992.0);
    return u < cfg_.random_skip_probability;
}

double LayerSkipController::calibrated_risk_for(double evidence) const noexcept {
    const double p = sigmoid_clamped(calibrated_logit(evidence, slope_, bias_));
    if (!finite(p)) return std::numeric_limits<double>::quiet_NaN();
    return 1.0 - p;
}

void LayerSkipController::fill_common(Decision & d, const StepContext & context) const {
    d.receipt_version = kReceiptVersion;
    d.execution_class = execution_class();
    d.policy = cfg_.policy;
    d.config_sha256 = config_sha256_;
    d.token_id = context.token_id;
    d.layer = context.layer;
    d.layer_count = context.layer_count;
    d.token_pinned = context.token_pinned;
    d.layer_critical = context.layer_critical;
    if (!d.layer_critical) {
        for (size_t i = 0; i < cfg_.critical_layers.size(); ++i) {
            if (cfg_.critical_layers[i] == context.layer) {
                d.layer_critical = true;
                break;
            }
        }
    }
}

Decision LayerSkipController::make_error_decision(const StepContext & context,
                                                  const Signals & signals,
                                                  Status status) const {
    Decision d;
    fill_common(d, context);
    d.input_sha256 = step_sha256(context, signals);
    d.status = status;
    d.reason = status_reason(status);
    d.action = Action::ExecuteLayer;
    d.skipped = false;
    finalize(d, context, signals);
    return d;
}

void LayerSkipController::finalize(Decision & d, const StepContext & context,
                                   const Signals & signals) const {
    d.receipt_version = kReceiptVersion;
    d.execution_class = execution_class();
    d.input_sha256 = step_sha256(context, signals);
    d.config_sha256 = config_sha256_;
    d.skipped = d.action != Action::ExecuteLayer;
    d.receipt_sha256 = decision_sha256(d);
}

Decision LayerSkipController::decide(const StepContext & context, const Signals & signals) {
    if (!config_valid_) {
        return make_error_decision(context, signals, Status::NodataInvalidConfig);
    }
    const Status sig_status = validate_signals(signals);
    if (sig_status != Status::Ok) {
        return make_error_decision(context, signals, sig_status);
    }
    if (context.layer_count == 0u || context.layer_count > kHardMaxLayers ||
        context.layer >= context.layer_count) {
        return make_error_decision(context, signals, Status::NodataInvalidContext);
    }

    auto existing = tokens_.find(context.token_id);
    if (existing != tokens_.end()) {
        const TokenState & ts = existing->second;
        if (ts.layer_count != context.layer_count) {
            return make_error_decision(context, signals, Status::NodataInvalidLayerOrder);
        }
        if (ts.has_last && context.layer <= ts.last_layer) {
            return make_error_decision(context, signals, Status::NodataInvalidLayerOrder);
        }
    } else if (tokens_.size() >= static_cast<size_t>(cfg_.max_tracked_tokens)) {
        auto victim = tokens_.begin();
        for (auto it = tokens_.begin(); it != tokens_.end(); ++it) {
            if (it->second.last_seq < victim->second.last_seq) victim = it;
        }
        tokens_.erase(victim);
    }
    TokenState & ts = tokens_[context.token_id];
    if (!ts.has_last) ts.layer_count = context.layer_count;

    Decision d;
    fill_common(d, context);
    d.max_skip_risk = cfg_.max_skip_risk;
    d.enter_risk_threshold = cfg_.max_skip_risk - 0.5 * cfg_.risk_hysteresis;
    d.stay_risk_threshold = cfg_.max_skip_risk + 0.5 * cfg_.risk_hysteresis;
    d.min_skip_confidence = cfg_.min_skip_confidence;
    const uint32_t skip_cap = layer_skip_cap(context.layer_count);
    const double ev = evidence_score(signals, cfg_.weights);
    if (!finite(ev)) {
        return make_error_decision(context, signals, Status::NodataNonFinite);
    }
    d.evidence = ev;

    auto sync_state = [&]() {
        d.skips_used = ts.skips_used;
        d.skips_remaining = ts.skips_used >= cfg_.max_skips_per_token
                                ? 0u
                                : cfg_.max_skips_per_token - ts.skips_used;
        d.layer_skip_cap = skip_cap;
        d.consecutive_skips = ts.consecutive_skips;
        d.cooldown_remaining = ts.cooldown_remaining;
        d.early_exited = ts.early_exited;
        d.fallback_full_compute = d.fallback_full_compute || ts.full_compute;
    };
    auto consume_layer = [&]() {
        ts.last_layer = context.layer;
        ts.has_last = true;
        ts.last_seq = ++seq_;
    };
    auto resolve_execute = [&](const char * why, Status status, bool set_fallback,
                               bool reset_hysteresis) -> Decision {
        d.action = Action::ExecuteLayer;
        d.status = status;
        d.reason = why;
        d.skipped = false;
        if (set_fallback) ts.full_compute = true;
        if (reset_hysteresis) {
            ts.in_skip_mode = false;
            ts.consecutive_skips = 0;
        }
        if (ts.cooldown_remaining > 0u) --ts.cooldown_remaining;
        consume_layer();
        sync_state();
        finalize(d, context, signals);
        return d;
    };
    auto resolve_skip = [&](Action action, uint32_t skipped_layers, const char * why) -> Decision {
        d.action = action;
        d.status = Status::Ok;
        d.reason = why;
        d.skipped = true;
        if (action == Action::EarlyExit) {
            ts.early_exited = true;
            ts.skips_used += skipped_layers;
            ts.cooldown_remaining = 0u;
            ts.consecutive_skips = 0u;
            ts.in_skip_mode = false;
        } else {
            ++ts.skips_used;
            ++ts.consecutive_skips;
            ts.cooldown_remaining = cfg_.skip_cooldown_layers;
            ts.in_skip_mode = true;
        }
        consume_layer();
        sync_state();
        finalize(d, context, signals);
        return d;
    };

    // Already early-exited token: report the tail as early-exit without
    // consuming budget or changing calibration.
    if (ts.early_exited) {
        d.action = Action::EarlyExit;
        d.status = Status::Ok;
        d.reason = "OK:early-exit-already";
        d.skipped = true;
        consume_layer();
        sync_state();
        finalize(d, context, signals);
        return d;
    }

    // Pinned tokens and critical layers always execute.
    if (context.token_pinned) {
        return resolve_execute("OK:pinned-token", Status::Ok, true, true);
    }
    if (d.layer_critical) {
        return resolve_execute("OK:protected-critical-layer", Status::Ok, false, true);
    }

    if (cfg_.policy == Policy::NoSkip) {
        return resolve_execute("OK:execute-layer", Status::Ok, false, true);
    }
    if (cfg_.policy == Policy::FixedSkip) {
        if (!fixed_skip_contains(context.layer)) {
            return resolve_execute("OK:execute-layer", Status::Ok, false, true);
        }
    } else if (cfg_.policy == Policy::RandomSkip) {
        if (!random_skip_wants(context.token_id, context.layer)) {
            return resolve_execute("OK:execute-layer", Status::Ok, false, true);
        }
    }

    bool early_gate_ok = false;
    if (cfg_.policy == Policy::Adaptive) {
        const CalibrationSnapshot snap = calibration_snapshot();
        d.calibration_certified = snap.certified;
        d.calibration_samples = snap.samples;
        d.calibration_accepted_samples = snap.accepted_samples;
        d.calibration_errors_at_threshold = snap.errors_at_threshold;
        d.empirical_risk = snap.empirical_risk_at_threshold;
        d.risk_upper = snap.risk_upper;
        const double risk = calibrated_risk_for(ev);
        if (!finite(risk)) {
            return make_error_decision(context, signals, Status::NodataNonFinite);
        }
        d.calibrated_risk = risk;
        d.calibrated_confidence = 1.0 - risk;

        if (!snap.certified && cfg_.require_certified_calibration) {
            const bool insufficient =
                snap.samples < cfg_.min_calibration_samples ||
                snap.accepted_samples < cfg_.min_accepted_calibration_samples ||
                snap.calibration_coverage < cfg_.min_calibration_coverage;
            const Status st = insufficient ? Status::NodataCalibrationInsufficient
                                           : Status::NodataCalibrationUncertified;
            return resolve_execute(status_reason(st), st, true, true);
        }
        if (ts.full_compute) {
            return resolve_execute("OK:fallback-full-compute", Status::Ok, true, true);
        }
        const double gate = ts.in_skip_mode ? d.stay_risk_threshold : d.enter_risk_threshold;
        const bool passes = risk <= gate && (1.0 - risk) >= cfg_.min_skip_confidence;
        if (!passes) {
            const bool low_conf = risk > d.stay_risk_threshold ||
                                  (1.0 - risk) < cfg_.min_skip_confidence;
            if (low_conf) {
                return resolve_execute("OK:low-confidence-fallback", Status::Ok, true, true);
            }
            return resolve_execute("OK:hysteresis-hold", Status::Ok, false, true);
        }
        early_gate_ok = risk <= cfg_.early_exit_max_risk &&
                        (1.0 - risk) >= cfg_.early_exit_min_confidence;
    }

    if (ts.cooldown_remaining > 0u) {
        return resolve_execute("OK:cooldown", Status::Ok, false, true);
    }
    if (ts.consecutive_skips >= cfg_.max_consecutive_skips) {
        return resolve_execute("OK:consecutive-cap", Status::Ok, false, true);
    }
    if (ts.skips_used >= cfg_.max_skips_per_token) {
        return resolve_execute(status_reason(Status::RedBudgetExhausted),
                               Status::RedBudgetExhausted, false, true);
    }
    if (ts.skips_used + 1u > skip_cap) {
        return resolve_execute(status_reason(Status::RedSkipCapExceeded),
                               Status::RedSkipCapExceeded, false, true);
    }

    if (cfg_.policy == Policy::Adaptive && cfg_.enable_early_exit && early_gate_ok) {
        const uint32_t remaining_layers = context.layer_count - context.layer;
        const uint32_t remaining_budget = cfg_.max_skips_per_token - ts.skips_used;
        const uint32_t remaining_cap = skip_cap - ts.skips_used;
        if (remaining_layers >= cfg_.early_exit_min_remaining_layers &&
            remaining_layers <= remaining_budget &&
            remaining_layers <= remaining_cap &&
            !critical_in_tail(context.layer, context.layer_count)) {
            return resolve_skip(Action::EarlyExit, remaining_layers, "OK:early-exit");
        }
    }
    return resolve_skip(Action::SkipLayer, 1u, "OK:skip-layer");
}

Status validate_synthetic_model(const SyntheticModel & model) noexcept {
    if (!finite(model.base_accuracy) || model.base_accuracy < 0.0 ||
        model.base_accuracy > 1.0) {
        return Status::NodataOutOfRange;
    }
    if (model.tokens.empty()) return Status::NodataInvalidContext;
    if (model.tokens.size() > kHardMaxSyntheticTokens) return Status::NodataOutOfRange;
    std::set<uint64_t> ids;
    for (size_t t = 0; t < model.tokens.size(); ++t) {
        const SyntheticToken & tok = model.tokens[t];
        if (!ids.insert(tok.token_id).second) return Status::NodataInvalidContext;
        if (tok.layers.empty() || tok.layers.size() > kHardMaxLayers ||
            tok.signals.size() != tok.layers.size()) {
            return Status::NodataInvalidContext;
        }
        for (size_t i = 0; i < tok.layers.size(); ++i) {
            const SyntheticLayerEffect & e = tok.layers[i];
            if (e.layer != static_cast<uint32_t>(i)) return Status::NodataInvalidLayerOrder;
            if (!finite(e.compute_cost) || !finite(e.accuracy_gain) ||
                !finite(e.skip_penalty)) {
                return Status::NodataNonFinite;
            }
            if (e.compute_cost <= 0.0 || e.accuracy_gain < 0.0 || e.skip_penalty < 0.0) {
                return Status::NodataOutOfRange;
            }
            const Status ss = validate_signals(tok.signals[i]);
            if (ss != Status::Ok) return ss;
        }
    }
    return Status::Ok;
}

std::string synthetic_metrics_sha256(const SyntheticMetrics & m) {
    std::string b;
    append_u32(b, m.receipt_version);
    append_string(b, m.execution_class);
    append_u8(b, static_cast<uint8_t>(m.policy));
    append_i32(b, static_cast<int32_t>(m.status));
    append_string(b, m.reason);
    append_u32(b, m.tokens);
    append_u32(b, m.total_layers);
    append_u32(b, m.executed_layers);
    append_u32(b, m.skipped_layers);
    append_u32(b, m.early_exit_tokens);
    append_u32(b, m.critical_layers);
    append_u32(b, m.critical_executed);
    append_u32(b, m.fallback_tokens);
    append_u32(b, m.red_decisions);
    append_u32(b, m.nodata_decisions);
    append_double(b, m.compute_cost);
    append_double(b, m.dense_compute_cost);
    append_double(b, m.compute_fraction);
    append_double(b, m.accuracy_proxy);
    append_double(b, m.no_skip_accuracy_proxy);
    append_double(b, m.accuracy_retention);
    append_string(b, m.config_sha256);
    return sha256_bytes(b);
}

Status verify_synthetic_metrics(const SyntheticMetrics & metrics) noexcept {
    if (metrics.receipt_sha256.size() != 64u) return Status::RedTamperDetected;
    try {
        return synthetic_metrics_sha256(metrics) == metrics.receipt_sha256
                   ? Status::Ok
                   : Status::RedTamperDetected;
    } catch (...) {
        return Status::RedTamperDetected;
    }
}

bool verify_synthetic_metrics_sha256(const SyntheticMetrics & metrics) noexcept {
    return verify_synthetic_metrics(metrics) == Status::Ok;
}

SyntheticMetrics evaluate_synthetic_model(const SyntheticModel & model,
                                          LayerSkipController & controller) {
    SyntheticMetrics m;
    m.execution_class = execution_class();
    m.policy = controller.config().policy;
    m.config_sha256 = controller.config_sha256();
    auto finish_metrics = [&]() -> SyntheticMetrics {
        m.receipt_sha256 = synthetic_metrics_sha256(m);
        return m;
    };
    if (!controller.config_valid()) {
        m.status = Status::NodataInvalidConfig;
        m.reason = status_reason(m.status);
        return finish_metrics();
    }
    const Status valid = validate_synthetic_model(model);
    if (valid != Status::Ok) {
        m.status = valid;
        m.reason = status_reason(valid);
        return finish_metrics();
    }
    controller.reset_runtime_state();

    Status first_error = Status::Ok;
    double accuracy_sum = 0.0;
    double dense_accuracy_sum = 0.0;
    const SyntheticToken * last_tok = nullptr;
    bool token_had_fallback = false;
    bool token_had_critical_violation = false;

    auto flush_token = [&]() {
        if (last_tok != nullptr && token_had_fallback) ++m.fallback_tokens;
        token_had_fallback = false;
        token_had_critical_violation = false;
    };

    for (size_t t = 0; t < model.tokens.size(); ++t) {
        flush_token();
        const SyntheticToken & tok = model.tokens[t];
        last_tok = &tok;
        double token_acc = model.base_accuracy;
        double dense_acc = model.base_accuracy;
        bool token_early_seen = false;

        for (size_t i = 0; i < tok.layers.size(); ++i) {
            const SyntheticLayerEffect & effect = tok.layers[i];
            StepContext ctx;
            ctx.token_id = tok.token_id;
            ctx.layer = effect.layer;
            ctx.layer_count = static_cast<uint32_t>(tok.layers.size());
            ctx.token_pinned = tok.pinned;
            ctx.layer_critical = effect.critical;

            const Decision d = controller.decide(ctx, tok.signals[i]);
            ++m.total_layers;
            if (d.status != Status::Ok) {
                if (status_is_nodata(d.status)) {
                    if (first_error == Status::Ok) first_error = d.status;
                    ++m.nodata_decisions;
                } else if (status_is_red(d.status) &&
                           d.status != Status::RedCriticalViolation) {
                    // Budget/cap RED is expected policy saturation while the
                    // synthetic curve runs to completion; count it explicitly.
                    ++m.red_decisions;
                }
            }
            if (d.fallback_full_compute) token_had_fallback = true;
            if (d.layer_critical) {
                ++m.critical_layers;
                if (d.action == Action::ExecuteLayer) {
                    ++m.critical_executed;
                } else {
                    if (first_error == Status::Ok) first_error = Status::RedCriticalViolation;
                    if (!token_had_critical_violation) {
                        ++m.red_decisions;
                        token_had_critical_violation = true;
                    }
                }
            }
            if (d.action == Action::ExecuteLayer) {
                ++m.executed_layers;
                m.compute_cost += effect.compute_cost;
                token_acc += effect.accuracy_gain;
            } else {
                ++m.skipped_layers;
                token_acc -= effect.skip_penalty;
                if (d.action == Action::EarlyExit && !token_early_seen) {
                    ++m.early_exit_tokens;
                    token_early_seen = true;
                }
            }
            m.dense_compute_cost += effect.compute_cost;
            dense_acc += effect.accuracy_gain;
        }
        accuracy_sum += clampd(token_acc, 0.0, 1.0);
        dense_accuracy_sum += clampd(dense_acc, 0.0, 1.0);
    }
    flush_token();
    m.tokens = static_cast<uint32_t>(model.tokens.size());
    m.accuracy_proxy = accuracy_sum / static_cast<double>(m.tokens);
    m.no_skip_accuracy_proxy = dense_accuracy_sum / static_cast<double>(m.tokens);
    if (m.no_skip_accuracy_proxy > 0.0) {
        m.accuracy_retention = m.accuracy_proxy / m.no_skip_accuracy_proxy;
    }
    m.compute_fraction = m.dense_compute_cost > 0.0
                             ? m.compute_cost / m.dense_compute_cost
                             : 0.0;
    if (first_error != Status::Ok) {
        m.status = first_error;
        m.reason = status_reason(first_error);
    } else {
        m.status = Status::Ok;
        m.reason = "OK";
    }
    return finish_metrics();
}

} // namespace layer_skip
} // namespace cyber_llama
