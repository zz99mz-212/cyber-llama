// Deterministic online KV-compression policy selector / tuner (R189 prototype).
//
// Purely classical CPU control logic on the C++17 standard library:
//   - typed telemetry validation (missing / non-finite / insufficient /
//     invalid / unsafe => typed NODATA or RED, no learning-state mutation),
//   - deterministic cost model for the candidate compression configs,
//   - bounded UCB bandit + decaying epsilon exploration + recency decay,
//   - hysteresis + minimum dwell to prevent oscillation,
//   - hard quality floor, VRAM/latency guards and per-layer/global budgets,
//   - bounded multiplicative e-process safety gate with lossless fallback,
//   - canonical config strings and SHA-256 decision receipts.
//
// No quantum algorithm, speedup or hardware claim is made.

#include "cyber_llama/kv_compression_tuner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>

namespace cyber_llama {
namespace kvtune {

namespace {

constexpr uint32_t kNoArm = 0xFFFFFFFFu;

double clamp_d(double v, double lo, double hi) noexcept {
    if (!(v == v)) return lo; // NaN
    return std::max(lo, std::min(v, hi));
}

uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) noexcept {
    if (hi < lo) return lo;
    return std::max(lo, std::min(v, hi));
}

bool finite_d(double v) noexcept { return std::isfinite(v); }

double canon_d(double v) noexcept { return v == 0.0 ? 0.0 : v; }

bool quality_breach(
        const KvTelemetry & tel,
        double observed_quality,
        const KvTunerConfig & cfg) noexcept {
    return observed_quality < cfg.quality_floor ||
           tel.reconstruction_error > cfg.error_ceiling ||
           tel.attention_kl > cfg.attention_kl_ceiling ||
           tel.drift > cfg.drift_ceiling ||
           tel.acceptance < cfg.min_acceptance ||
           tel.quality_violations > cfg.max_quality_violations;
}

bool resource_breach(const KvTelemetry & tel, const KvTunerConfig & cfg) noexcept {
    return tel.current_vram_bytes > cfg.budget.global_vram_bytes ||
           tel.current_latency_us > cfg.budget.latency_budget_us;
}

double observed_quality(const KvTelemetry & tel) noexcept {
    if (!tel.present) return 0.0;
    const double q = (1.0 - clamp_d(tel.reconstruction_error, 0.0, 1.0)) *
                     (1.0 - clamp_d(tel.attention_kl, 0.0, 1.0)) *
                     (1.0 - clamp_d(tel.drift, 0.0, 1.0)) *
                     clamp_d(tel.acceptance, 0.0, 1.0);
    return clamp_d(q, 0.0, 1.0);
}

// Conservative model-side prediction of the observed quality for an estimate
// under an assumed attention sensitivity. It mirrors the synthetic response
// model and is used only as a pre-selection guard, never as evidence.
double predicted_quality(const KvCostEstimate & est, double sensitivity) noexcept {
    const double s = clamp_d(sensitivity, 0.0, 1.0);
    const double err = clamp_d(est.estimated_error, 0.0, 1.0);
    const double re = clamp_d(err * (1.0 + 2.0 * s), 0.0, 1.0);
    const double kl = clamp_d(err * (0.5 + s), 0.0, 1.0);
    const double acc = clamp_d(1.0 - 1.5 * err * (0.5 + s), 0.0, 1.0);
    return clamp_d((1.0 - re) * (1.0 - kl) * acc, 0.0, 1.0);
}

struct TelemetryValidation {
    KvTunerStatus status = KvTunerStatus::Ok;
    const char * reason = "OK";
    bool ok = false;
};

TelemetryValidation validate_telemetry(
        const KvTelemetry & tel,
        const KvTunerConfig & cfg) noexcept {
    TelemetryValidation v;
    if (!tel.present) {
        v.status = KvTunerStatus::NoDataMissing;
        v.reason = "NODATA:missing-telemetry";
        return v;
    }
    if (!finite_d(tel.reconstruction_error) || !finite_d(tel.attention_kl) ||
        !finite_d(tel.drift) || !finite_d(tel.acceptance) ||
        !finite_d(tel.current_latency_us)) {
        v.status = KvTunerStatus::NoDataNonFinite;
        v.reason = "NODATA:non-finite";
        return v;
    }
    if (tel.sample_count < cfg.min_samples) {
        v.status = KvTunerStatus::NoDataInsufficient;
        v.reason = "NODATA:insufficient-samples";
        return v;
    }
    if (tel.reconstruction_error < 0.0 || tel.reconstruction_error > 1.0 ||
        tel.attention_kl < 0.0 || tel.attention_kl > 1.0e6 ||
        tel.drift < 0.0 || tel.drift > 1.0 ||
        tel.acceptance < 0.0 || tel.acceptance > 1.0 ||
        tel.current_latency_us < 0.0) {
        v.status = KvTunerStatus::NoDataInvalid;
        v.reason = "NODATA:invalid-telemetry";
        return v;
    }
    v.ok = true;
    return v;
}

std::string telemetry_canonical(const KvTelemetry & tel) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "kvcomp-tel/v1|present=%u|n=%llu|re=%.6f|kl=%.6f|drift=%.6f|acc=%.6f|qv=%u|vram=%llu|lat=%.6f",
                  tel.present ? 1u : 0u,
                  static_cast<unsigned long long>(tel.sample_count),
                  canon_d(tel.reconstruction_error),
                  canon_d(tel.attention_kl),
                  canon_d(tel.drift),
                  canon_d(tel.acceptance),
                  tel.quality_violations,
                  static_cast<unsigned long long>(tel.current_vram_bytes),
                  canon_d(tel.current_latency_us));
    return std::string(buf);
}

std::string telemetry_digest(const KvTelemetry & tel) {
    return "sha256:" + sha256_hex(telemetry_canonical(tel));
}

constexpr uint32_t kSha256K[64] = {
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

inline uint32_t rotr32(uint32_t x, int n) noexcept {
    return (x >> n) | (x << (32 - n));
}

void sha256_compress(uint32_t h[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = hh + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;
        hh = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

} // namespace

// -----------------------------------------------------------------------------
// SHA-256
// -----------------------------------------------------------------------------

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        sha256_compress(h, data + i);
    }
    uint8_t block[64];
    std::memset(block, 0, sizeof(block));
    const size_t rem = len - i;
    if (rem > 0) {
        std::memcpy(block, data + i, rem);
    }
    block[rem] = 0x80u;
    if (rem >= 56) {
        sha256_compress(h, block);
        std::memset(block, 0, sizeof(block));
    }
    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ULL;
    for (int j = 0; j < 8; ++j) {
        block[63 - j] = static_cast<uint8_t>((bitlen >> (8 * j)) & 0xFFu);
    }
    sha256_compress(h, block);
    for (int j = 0; j < 8; ++j) {
        out[4 * j]     = static_cast<uint8_t>((h[j] >> 24) & 0xFFu);
        out[4 * j + 1] = static_cast<uint8_t>((h[j] >> 16) & 0xFFu);
        out[4 * j + 2] = static_cast<uint8_t>((h[j] >> 8) & 0xFFu);
        out[4 * j + 3] = static_cast<uint8_t>(h[j] & 0xFFu);
    }
}

std::string hex_digest(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (int i = 0; i < 32; ++i) {
        out[2 * i]     = kHex[(digest[i] >> 4) & 0x0Fu];
        out[2 * i + 1] = kHex[digest[i] & 0x0Fu];
    }
    return out;
}

std::string sha256_hex(const std::string & bytes) {
    uint8_t digest[32];
    sha256_bytes(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), digest);
    return hex_digest(digest);
}

// -----------------------------------------------------------------------------
// Candidate configuration
// -----------------------------------------------------------------------------

const char * kv_compression_kind_name(KvCompressionKind kind) noexcept {
    switch (kind) {
        case KvCompressionKind::Lossless:      return "lossless";
        case KvCompressionKind::NaiveQuant:    return "naive-quant";
        case KvCompressionKind::Spectral:      return "spectral";
        case KvCompressionKind::Tensor:        return "tensor";
        case KvCompressionKind::Rank:          return "rank";
        case KvCompressionKind::ErrorBudget:   return "error-budget";
        case KvCompressionKind::SalienceEvict: return "salience-evict";
    }
    return "unknown";
}

bool operator==(const KvCompressionConfig & a, const KvCompressionConfig & b) noexcept {
    return a.kind == b.kind &&
           a.quant_bits == b.quant_bits &&
           a.rank == b.rank &&
           a.spectral_components == b.spectral_components &&
           a.error_budget == b.error_budget &&
           a.salience_threshold == b.salience_threshold &&
           a.evict_tokens == b.evict_tokens;
}

bool operator!=(const KvCompressionConfig & a, const KvCompressionConfig & b) noexcept {
    return !(a == b);
}

bool kv_compression_config_valid(const KvCompressionConfig & cfg) noexcept {
    if (!finite_d(cfg.error_budget) || !finite_d(cfg.salience_threshold)) return false;
    switch (cfg.kind) {
        case KvCompressionKind::Lossless:
            return true;
        case KvCompressionKind::NaiveQuant:
            return cfg.quant_bits >= 2 && cfg.quant_bits <= 16;
        case KvCompressionKind::Spectral:
            return cfg.spectral_components >= 1 && cfg.spectral_components <= (1u << 20);
        case KvCompressionKind::Tensor:
        case KvCompressionKind::Rank:
            return cfg.rank >= 1 && cfg.rank <= (1u << 20);
        case KvCompressionKind::ErrorBudget:
            return cfg.error_budget > 0.0 && cfg.error_budget <= 1.0;
        case KvCompressionKind::SalienceEvict:
            return cfg.evict_tokens >= 1 &&
                   cfg.salience_threshold >= 0.0 && cfg.salience_threshold <= 1.0;
    }
    return false;
}

std::string kv_compression_config_canonical(const KvCompressionConfig & cfg) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "kvcomp-cfg/v1|kind=%u|bits=%u|rank=%u|spec=%u|eb=%.6f|sal=%.6f|evict=%u",
                  static_cast<unsigned>(cfg.kind),
                  static_cast<unsigned>(cfg.quant_bits),
                  cfg.rank,
                  cfg.spectral_components,
                  canon_d(cfg.error_budget),
                  canon_d(cfg.salience_threshold),
                  cfg.evict_tokens);
    return std::string(buf);
}

std::string kv_compression_config_digest(const KvCompressionConfig & cfg) {
    return "sha256:" + sha256_hex(kv_compression_config_canonical(cfg));
}

// -----------------------------------------------------------------------------
// Cost model
// -----------------------------------------------------------------------------

uint64_t kv_lossless_bytes_per_token(const KvWorkloadShape & shape) noexcept {
    const uint64_t heads = std::max<uint32_t>(1, shape.heads);
    const uint64_t head_dim = std::max<uint32_t>(1, shape.head_dim);
    return 2ULL * heads * head_dim * 2ULL; // K and V, fp16 storage
}

KvCostEstimate kv_estimate_cost(
        const KvCompressionConfig & cfg,
        const KvWorkloadShape & shape) noexcept {
    const uint64_t lossless_bpt = kv_lossless_bytes_per_token(shape);
    const double head_dim = static_cast<double>(std::max<uint32_t>(1, shape.head_dim));
    const double context = static_cast<double>(std::max<uint32_t>(1, shape.context_tokens));
    const uint64_t layers = std::max<uint32_t>(1, shape.layers);

    double factor = 1.0;
    double latency_factor = 1.0;
    double error = 0.0;

    switch (cfg.kind) {
        case KvCompressionKind::Lossless:
            break;
        case KvCompressionKind::NaiveQuant: {
            const double bits = static_cast<double>(clamp_u32(cfg.quant_bits, 2, 16));
            factor = clamp_d(bits / 16.0, 0.05, 1.0);
            error = 0.02 * (16.0 / bits - 1.0);
            latency_factor = 0.80;
            break;
        }
        case KvCompressionKind::Spectral: {
            const double frac = clamp_d(static_cast<double>(cfg.spectral_components) / head_dim, 0.05, 1.0);
            factor = frac;
            error = 0.20 * std::pow(1.0 - frac, 1.5);
            latency_factor = 0.90 + 0.60 * frac;
            break;
        }
        case KvCompressionKind::Tensor: {
            const double frac = clamp_d(static_cast<double>(cfg.rank) / head_dim, 0.05, 1.0);
            factor = frac;
            error = 0.30 * std::pow(1.0 - frac, 1.2);
            latency_factor = 1.15;
            break;
        }
        case KvCompressionKind::Rank: {
            const double frac = clamp_d(static_cast<double>(cfg.rank) / head_dim, 0.05, 1.0);
            factor = frac;
            error = 0.25 * std::pow(1.0 - frac, 1.3);
            latency_factor = 1.05;
            break;
        }
        case KvCompressionKind::ErrorBudget: {
            const double eb = clamp_d(cfg.error_budget, 0.005, 0.5);
            factor = clamp_d(4.0 * eb, 0.05, 1.0);
            error = eb;
            latency_factor = 1.10;
            break;
        }
        case KvCompressionKind::SalienceEvict: {
            const double frac = clamp_d(static_cast<double>(cfg.evict_tokens) / context, 0.0, 0.90);
            factor = 1.0 - frac;
            error = 0.15 * frac;
            latency_factor = 0.70;
            break;
        }
    }

    KvCostEstimate est;
    est.bytes_per_token = static_cast<uint64_t>(
            std::max(1.0, std::floor(static_cast<double>(lossless_bpt) * factor + 0.5)));
    est.layer_vram_bytes = est.bytes_per_token * static_cast<uint64_t>(std::max<uint32_t>(1, shape.context_tokens));
    est.total_vram_bytes = est.layer_vram_bytes * layers;
    est.latency_us_per_token = 50.0 * latency_factor;
    est.estimated_error = clamp_d(error, 0.0, 1.0);
    est.estimated_quality = clamp_d(1.0 - est.estimated_error, 0.0, 1.0);
    est.compression_ratio = static_cast<double>(lossless_bpt) /
                            static_cast<double>(std::max<uint64_t>(1, est.bytes_per_token));
    return est;
}

// -----------------------------------------------------------------------------
// Status, config validation
// -----------------------------------------------------------------------------

const char * kv_tuner_status_reason(KvTunerStatus status) noexcept {
    switch (status) {
        case KvTunerStatus::Ok:                 return "OK";
        case KvTunerStatus::FallbackLossless:   return "OK:fallback-lossless";
        case KvTunerStatus::RedQualityFloor:    return "RED:quality-floor";
        case KvTunerStatus::RedSafety:          return "RED:safety-breach";
        case KvTunerStatus::RedUnsafe:          return "RED:unsafe-resource";
        case KvTunerStatus::NoDataMissing:      return "NODATA:missing-telemetry";
        case KvTunerStatus::NoDataNonFinite:    return "NODATA:non-finite";
        case KvTunerStatus::NoDataInsufficient: return "NODATA:insufficient-samples";
        case KvTunerStatus::NoDataInvalid:      return "NODATA:invalid-telemetry";
        case KvTunerStatus::NoDataUnsafe:       return "NODATA:unsafe-resource";
        case KvTunerStatus::NoDataTampered:     return "NODATA:tampered-receipt";
        case KvTunerStatus::InvalidConfig:      return "NODATA:invalid-config";
    }
    return "NODATA:unknown-status";
}

const char * kv_tuner_execution_class() noexcept {
    return "classical-cpu-deterministic-synthetic";
}

bool kv_tuner_config_valid(const KvTunerConfig & cfg, const char ** reason) noexcept {
    const auto fail = [reason](const char * r) {
        if (reason) *reason = r;
        return false;
    };
    if (cfg.shape.layers == 0) return fail("INVALID:shape-layers");
    if (cfg.shape.heads == 0) return fail("INVALID:shape-heads");
    if (cfg.shape.head_dim == 0) return fail("INVALID:shape-head-dim");
    if (cfg.shape.context_tokens == 0) return fail("INVALID:shape-context");
    if (cfg.budget.global_vram_bytes == 0) return fail("INVALID:budget-global-vram");
    if (cfg.budget.per_layer_vram_bytes == 0) return fail("INVALID:budget-per-layer-vram");
    if (cfg.budget.per_layer_vram_bytes > cfg.budget.global_vram_bytes) {
        return fail("INVALID:budget-per-layer-exceeds-global");
    }
    if (!finite_d(cfg.budget.global_error_ceiling) || cfg.budget.global_error_ceiling <= 0.0 ||
        cfg.budget.global_error_ceiling > 1.0) return fail("INVALID:budget-global-error");
    if (!finite_d(cfg.budget.per_layer_error_ceiling) || cfg.budget.per_layer_error_ceiling <= 0.0 ||
        cfg.budget.per_layer_error_ceiling > 1.0) return fail("INVALID:budget-per-layer-error");
    if (!finite_d(cfg.budget.latency_budget_us) || cfg.budget.latency_budget_us <= 0.0) {
        return fail("INVALID:budget-latency");
    }
    if (cfg.min_samples < 1) return fail("INVALID:min-samples");
    if (!finite_d(cfg.exploration_c) || cfg.exploration_c < 0.0) return fail("INVALID:exploration-c");
    if (!finite_d(cfg.exploration_decay) || cfg.exploration_decay < 0.0) return fail("INVALID:exploration-decay");
    if (!finite_d(cfg.reward_decay) || cfg.reward_decay <= 0.0 || cfg.reward_decay >= 1.0) {
        return fail("INVALID:reward-decay");
    }
    if (!finite_d(cfg.hysteresis_margin) || cfg.hysteresis_margin < 0.0) return fail("INVALID:hysteresis");
    if (cfg.dwell_steps < 1) return fail("INVALID:dwell");
    if (!finite_d(cfg.epsilon0) || cfg.epsilon0 < 0.0 || cfg.epsilon0 > 1.0) return fail("INVALID:epsilon");
    if (!finite_d(cfg.epsilon_decay) || cfg.epsilon_decay < 0.0) return fail("INVALID:epsilon-decay");
    if (!finite_d(cfg.quality_floor) || cfg.quality_floor <= 0.0 || cfg.quality_floor > 1.0) {
        return fail("INVALID:quality-floor");
    }
    if (!finite_d(cfg.error_ceiling) || cfg.error_ceiling <= 0.0 || cfg.error_ceiling > 1.0) {
        return fail("INVALID:error-ceiling");
    }
    if (!finite_d(cfg.attention_kl_ceiling) || cfg.attention_kl_ceiling <= 0.0) {
        return fail("INVALID:kl-ceiling");
    }
    if (!finite_d(cfg.drift_ceiling) || cfg.drift_ceiling < 0.0 || cfg.drift_ceiling > 1.0) {
        return fail("INVALID:drift-ceiling");
    }
    if (!finite_d(cfg.min_acceptance) || cfg.min_acceptance < 0.0 || cfg.min_acceptance > 1.0) {
        return fail("INVALID:min-acceptance");
    }
    if (!finite_d(cfg.assumed_sensitivity) ||
        cfg.assumed_sensitivity < 0.0 || cfg.assumed_sensitivity > 1.0) {
        return fail("INVALID:assumed-sensitivity");
    }
    if (!finite_d(cfg.quality_margin) || cfg.quality_margin < 0.0 || cfg.quality_margin > 1.0) {
        return fail("INVALID:quality-margin");
    }
    if (!finite_d(cfg.compression_weight) || cfg.compression_weight < 0.0) return fail("INVALID:compression-weight");
    if (!finite_d(cfg.latency_weight) || cfg.latency_weight < 0.0) return fail("INVALID:latency-weight");
    if (!finite_d(cfg.e_safe_factor) || cfg.e_safe_factor < 1.0) return fail("INVALID:e-safe-factor");
    if (!finite_d(cfg.e_breach_factor) || cfg.e_breach_factor <= 0.0 || cfg.e_breach_factor >= 1.0) {
        return fail("INVALID:e-breach-factor");
    }
    if (!finite_d(cfg.e_fallback_threshold) || cfg.e_fallback_threshold <= 0.0) {
        return fail("INVALID:e-threshold");
    }
    if (cfg.seed == 0) return fail("INVALID:seed-zero");
    if (cfg.quarantine_steps < 1) return fail("INVALID:quarantine-steps");
    if (reason) *reason = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// Receipts
// -----------------------------------------------------------------------------

std::string kv_decision_receipt_canonical(const KvTunerDecision & d) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "kvcomp-receipt/v1|step=%llu|layer=%u|arm=%u|status=%d|allowed=%u|accepted=%u|fallback=%u|q=%.6f|est_err=%.6f|est_q=%.6f|vram=%llu|lat=%.6f|cfg=%s|tel=%s",
                  static_cast<unsigned long long>(d.step),
                  d.layer,
                  d.arm,
                  static_cast<int>(d.status),
                  d.allowed ? 1u : 0u,
                  d.accepted_telemetry ? 1u : 0u,
                  d.used_fallback ? 1u : 0u,
                  canon_d(d.quality_observed),
                  canon_d(d.estimate.estimated_error),
                  canon_d(d.estimate.estimated_quality),
                  static_cast<unsigned long long>(d.estimate.layer_vram_bytes),
                  canon_d(d.estimate.latency_us_per_token),
                  d.config_digest.c_str(),
                  d.telemetry_digest.c_str());
    return std::string(buf);
}

bool kv_verify_decision_receipt(const KvTunerDecision & d) {
    if (d.telemetry_digest.empty()) return false;
    if (d.config_digest != kv_compression_config_digest(d.config)) return false;
    const std::string expected = "sha256:" + sha256_hex(kv_decision_receipt_canonical(d));
    return expected == d.receipt_digest;
}

KvTunerStatus kv_decision_integrity_status(const KvTunerDecision & d) {
    return kv_verify_decision_receipt(d) ? KvTunerStatus::Ok : KvTunerStatus::NoDataTampered;
}

// -----------------------------------------------------------------------------
// Online controller
// -----------------------------------------------------------------------------

OnlineKvCompressionTuner::OnlineKvCompressionTuner(KvTunerConfig cfg)
    : cfg_(cfg) {
    config_valid_ = kv_tuner_config_valid(cfg_, &config_error_);
    build_candidates();
    const uint32_t layers = std::max<uint32_t>(1, cfg_.shape.layers);
    layers_.resize(layers);
    for (LayerState & layer : layers_) {
        layer.arms.resize(candidates_.size());
        layer.sensitivity_estimate = cfg_.assumed_sensitivity;
    }
    rng_state_ = cfg_.seed != 0 ? cfg_.seed : 1ULL;
}

void OnlineKvCompressionTuner::build_candidates() {
    const KvWorkloadShape & shape = cfg_.shape;
    const uint32_t head_dim = std::max<uint32_t>(1, shape.head_dim);
    const uint32_t context = std::max<uint32_t>(1, shape.context_tokens);

    candidates_.clear();
    candidates_.push_back(KvCompressionConfig{}); // lossless

    KvCompressionConfig quant8;
    quant8.kind = KvCompressionKind::NaiveQuant;
    quant8.quant_bits = 8;
    candidates_.push_back(quant8);

    KvCompressionConfig quant4;
    quant4.kind = KvCompressionKind::NaiveQuant;
    quant4.quant_bits = 4;
    candidates_.push_back(quant4);

    KvCompressionConfig spectral;
    spectral.kind = KvCompressionKind::Spectral;
    spectral.spectral_components = std::max<uint32_t>(1, head_dim / 2);
    candidates_.push_back(spectral);

    KvCompressionConfig tensor;
    tensor.kind = KvCompressionKind::Tensor;
    tensor.rank = std::max<uint32_t>(1, head_dim / 2);
    candidates_.push_back(tensor);

    KvCompressionConfig rank;
    rank.kind = KvCompressionKind::Rank;
    rank.rank = std::max<uint32_t>(1, head_dim / 4);
    candidates_.push_back(rank);

    KvCompressionConfig error_budget;
    error_budget.kind = KvCompressionKind::ErrorBudget;
    error_budget.error_budget = 0.05;
    candidates_.push_back(error_budget);

    KvCompressionConfig salience;
    salience.kind = KvCompressionKind::SalienceEvict;
    salience.salience_threshold = 0.5;
    salience.evict_tokens = std::max<uint32_t>(1, context / 4);
    candidates_.push_back(salience);

    lossless_arm_ = 0;
}

uint64_t OnlineKvCompressionTuner::next_random() {
    // SplitMix64.
    rng_state_ += 0x9E3779B97F4A7C15ULL;
    uint64_t z = rng_state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double OnlineKvCompressionTuner::epsilon_at(uint64_t step) const noexcept {
    const double eps = cfg_.epsilon0 * std::exp(-cfg_.epsilon_decay * static_cast<double>(step));
    return clamp_d(eps, 0.0, 1.0);
}

KvCompressionConfig OnlineKvCompressionTuner::active_config(uint32_t layer) const {
    if (layer < layers_.size() && layers_[layer].has_active) {
        return candidates_[layers_[layer].active_arm];
    }
    return candidates_[lossless_arm_];
}

uint32_t OnlineKvCompressionTuner::active_arm(uint32_t layer) const {
    if (layer < layers_.size() && layers_[layer].has_active) {
        return layers_[layer].active_arm;
    }
    return lossless_arm_;
}

bool OnlineKvCompressionTuner::eligible_under_budget(
        const KvCompressionConfig & cand,
        const KvCostEstimate & est,
        uint32_t layer) const {
    if (!kv_compression_config_valid(cand)) return false;
    if (est.layer_vram_bytes > cfg_.budget.per_layer_vram_bytes) return false;
    if (est.estimated_error > cfg_.budget.per_layer_error_ceiling) return false;
    if (est.estimated_error > cfg_.budget.global_error_ceiling) return false;
    if (est.latency_us_per_token > cfg_.budget.latency_budget_us) return false;

    // Conservative predicted-quality guard: never open an arm that the
    // current per-layer sensitivity estimate says could breach the floor.
    const double predicted = predicted_quality(est, layers_[layer].sensitivity_estimate);
    if (predicted < cfg_.quality_floor + cfg_.quality_margin) return false;

    const LayerState & L = layers_[layer];
    const uint64_t proposed = global_selected_bytes_ - L.selected_bytes + est.layer_vram_bytes;
    if (proposed > cfg_.budget.global_vram_bytes) return false;
    return true;
}

uint32_t OnlineKvCompressionTuner::select_arm(uint32_t layer) {
    LayerState & L = layers_[layer];
    const uint32_t active = L.has_active ? L.active_arm : lossless_arm_;

    std::vector<uint32_t> eligible;
    eligible.reserve(candidates_.size());
    for (uint32_t arm = 0; arm < candidates_.size(); ++arm) {
        const KvCostEstimate est = kv_estimate_cost(candidates_[arm], cfg_.shape);
        if (eligible_under_budget(candidates_[arm], est, layer)) {
            eligible.push_back(arm);
        }
    }
    if (eligible.empty()) return kNoArm;

    const auto is_eligible = [&eligible](uint32_t arm) {
        return std::find(eligible.begin(), eligible.end(), arm) != eligible.end();
    };

    // Safety cooldown after a fallback: stay on the exact baseline while it
    // lasts (still respecting the budget filter).
    if (cooldown_remaining_ > 0) {
        return is_eligible(lossless_arm_) ? lossless_arm_ : eligible.front();
    }

    const bool can_switch = !L.has_active ||
            (step_ >= L.last_switch_step + static_cast<uint64_t>(cfg_.dwell_steps));

    if (!can_switch) {
        return is_eligible(active) ? active : eligible.front();
    }

    // Probation: a quarantined arm becomes retryable once its cooldown has
    // elapsed. The predicted-quality guard still has to admit it.
    for (uint32_t arm : eligible) {
        ArmState & a = L.arms[arm];
        if (arm != lossless_arm_ &&
            a.e_value < cfg_.e_fallback_threshold &&
            step_ >= a.retry_after_step) {
            a.e_value = cfg_.e_fallback_threshold;
            a.retry_after_step = 0;
        }
    }

    // Deterministic exploration sweep: try every eligible arm once.
    for (uint32_t arm : eligible) {
        const ArmState & a = L.arms[arm];
        if (a.pulls == 0 && (arm == lossless_arm_ || a.e_value >= cfg_.e_fallback_threshold)) {
            return arm;
        }
    }

    const auto ucb = [this, &L](uint32_t arm) {
        const ArmState & a = L.arms[arm];
        const double pulls = static_cast<double>(a.pulls);
        const double c = cfg_.exploration_c *
                std::exp(-cfg_.exploration_decay * static_cast<double>(step_));
        const double bonus = c *
                std::sqrt(std::log(static_cast<double>(step_) + 2.0) / (pulls + 1.0));
        return a.mean_reward + bonus;
    };

    uint32_t best = eligible.front();
    double best_score = ucb(best);
    for (uint32_t arm : eligible) {
        const double score = ucb(arm);
        if (score > best_score + 1e-12) {
            best = arm;
            best_score = score;
        }
    }

    // Decaying epsilon exploration (still respects dwell).
    const double u = static_cast<double>(next_random() >> 11) * (1.0 / 9007199254740992.0);
    if (u < epsilon_at(step_) && eligible.size() > 1) {
        return eligible[static_cast<size_t>(next_random() % eligible.size())];
    }

    // Hysteresis: only leave the active arm on a clear margin.
    if (best != active && is_eligible(active)) {
        const double active_score = ucb(active);
        if (best_score > active_score + cfg_.hysteresis_margin) {
            return best;
        }
        return active;
    }
    return best;
}

void OnlineKvCompressionTuner::commit_selection(uint32_t layer, uint32_t arm) {
    LayerState & L = layers_[layer];
    const uint64_t bytes = kv_estimate_cost(candidates_[arm], cfg_.shape).layer_vram_bytes;
    global_selected_bytes_ = global_selected_bytes_ - L.selected_bytes + bytes;
    L.selected_bytes = bytes;
    if (!L.has_active || L.active_arm != arm) {
        L.last_switch_step = step_;
    }
    L.active_arm = arm;
    L.has_active = true;
}

KvTunerDecision OnlineKvCompressionTuner::make_decision(
        KvTunerStatus status,
        bool allowed,
        bool accepted,
        bool fallback,
        const char * reason,
        uint32_t arm,
        uint32_t layer,
        const KvTelemetry & telemetry,
        double quality_observed) {
    KvTunerDecision d;
    d.status = status;
    d.allowed = allowed;
    d.accepted_telemetry = accepted;
    d.used_fallback = fallback;
    d.reason = reason;
    d.arm = arm < candidates_.size() ? arm : lossless_arm_;
    d.layer = layer;
    d.config = candidates_[d.arm];
    d.estimate = kv_estimate_cost(d.config, cfg_.shape);
    d.step = step_;
    d.quality_observed = quality_observed;
    d.telemetry_digest = telemetry_digest(telemetry);
    d.config_digest = kv_compression_config_digest(d.config);
    d.receipt_digest = "sha256:" + sha256_hex(kv_decision_receipt_canonical(d));
    d.execution_class = kv_tuner_execution_class();
    return d;
}

KvTunerDecision OnlineKvCompressionTuner::fallback_decision(
        KvTunerStatus status,
        uint32_t layer,
        const KvTelemetry & telemetry,
        double quality_observed) {
    LayerState & L = layers_[layer];
    const KvCostEstimate lossless_est = kv_estimate_cost(candidates_[lossless_arm_], cfg_.shape);
    const uint64_t proposed = global_selected_bytes_ - L.selected_bytes + lossless_est.layer_vram_bytes;
    const bool fits = lossless_est.layer_vram_bytes <= cfg_.budget.per_layer_vram_bytes &&
                      proposed <= cfg_.budget.global_vram_bytes &&
                      telemetry.current_vram_bytes <= cfg_.budget.global_vram_bytes &&
                      telemetry.current_latency_us <= cfg_.budget.latency_budget_us;

    if (fits) {
        commit_selection(layer, lossless_arm_);
        cooldown_remaining_ = std::max(cooldown_remaining_, cfg_.safety_cooldown);
        ++fallbacks_;
        return make_decision(
                status, true, true, true, kv_tuner_status_reason(status),
                lossless_arm_, layer, telemetry, quality_observed);
    }

    // Even the exact baseline does not fit: typed NODATA, nothing executed.
    return make_decision(
            KvTunerStatus::NoDataUnsafe, false, true, true,
            kv_tuner_status_reason(KvTunerStatus::NoDataUnsafe),
            lossless_arm_, layer, telemetry, quality_observed);
}

KvTunerDecision OnlineKvCompressionTuner::decide(const KvTelemetry & telemetry, uint32_t layer) {
    if (!config_valid_) {
        ++rejected_;
        const KvCompressionConfig safe = KvCompressionConfig{};
        KvTunerDecision d;
        d.status = KvTunerStatus::InvalidConfig;
        d.reason = kv_tuner_status_reason(KvTunerStatus::InvalidConfig);
        d.layer = layer;
        d.config = safe;
        d.estimate = kv_estimate_cost(safe, cfg_.shape);
        d.step = step_;
        d.telemetry_digest = telemetry_digest(telemetry);
        d.config_digest = kv_compression_config_digest(d.config);
        d.receipt_digest = "sha256:" + sha256_hex(kv_decision_receipt_canonical(d));
        d.execution_class = kv_tuner_execution_class();
        return d;
    }
    if (layer >= layers_.size()) {
        ++rejected_;
        const uint32_t cur = lossless_arm_;
        return make_decision(
                KvTunerStatus::NoDataInvalid, false, false, false,
                "NODATA:invalid-layer", cur, layer, telemetry, 0.0);
    }

    LayerState & L = layers_[layer];
    const uint32_t cur = L.has_active ? L.active_arm : lossless_arm_;

    const TelemetryValidation v = validate_telemetry(telemetry, cfg_);
    if (!v.ok) {
        ++rejected_;
        return make_decision(v.status, false, false, false, v.reason, cur, layer, telemetry, 0.0);
    }

    const double quality = observed_quality(telemetry);
    ArmState & a = L.arms[cur];
    const KvCostEstimate cur_est = kv_estimate_cost(candidates_[cur], cfg_.shape);
    const double compression_gain =
            1.0 - static_cast<double>(cur_est.bytes_per_token) /
                  static_cast<double>(std::max<uint64_t>(1, kv_lossless_bytes_per_token(cfg_.shape)));
    const double latency_excess = clamp_d(
            telemetry.current_latency_us / cfg_.budget.latency_budget_us - 1.0, 0.0, 1.0);
    const double reward = clamp_d(
            quality + cfg_.compression_weight * compression_gain -
            cfg_.latency_weight * latency_excess, 0.0, 2.0);

    ++a.pulls;
    a.mean_reward = (a.pulls == 1)
            ? reward
            : cfg_.reward_decay * a.mean_reward + (1.0 - cfg_.reward_decay) * reward;
    a.last_pull_step = step_;

    // Adapt the per-layer sensitivity estimate from the observed response of
    // the arm that actually produced this telemetry. Lossless feedback carries
    // no error signal, so it leaves the estimate unchanged.
    if (cur_est.estimated_error > 1.0e-6) {
        const double observed_sensitivity = clamp_d(
                (telemetry.reconstruction_error / cur_est.estimated_error - 1.0) / 2.0,
                0.0, 1.0);
        L.sensitivity_estimate = clamp_d(
                0.7 * L.sensitivity_estimate + 0.3 * observed_sensitivity, 0.0, 1.0);
    }

    const bool q_breach = quality_breach(telemetry, quality, cfg_);
    const bool r_breach = resource_breach(telemetry, cfg_) ||
            cur_est.layer_vram_bytes > cfg_.budget.per_layer_vram_bytes;
    if (q_breach || r_breach) {
        ++a.safety_breaches;
        a.e_value *= cfg_.e_breach_factor;
        if (cur != lossless_arm_ &&
            a.e_value < cfg_.e_fallback_threshold &&
            a.retry_after_step == 0) {
            a.retry_after_step = step_ + static_cast<uint64_t>(cfg_.quarantine_steps);
        }
    } else {
        a.e_value = std::min(a.e_value * cfg_.e_safe_factor, 1.0e9);
    }

    ++accepted_;

    if (q_breach) {
        const KvTunerDecision d = fallback_decision(
                KvTunerStatus::RedQualityFloor, layer, telemetry, quality);
        ++step_;
        return d;
    }
    if (cur != lossless_arm_ && a.e_value < cfg_.e_fallback_threshold) {
        const KvTunerDecision d = fallback_decision(
                KvTunerStatus::RedSafety, layer, telemetry, quality);
        ++step_;
        return d;
    }
    if (r_breach) {
        const KvTunerDecision d = fallback_decision(
                KvTunerStatus::RedUnsafe, layer, telemetry, quality);
        ++step_;
        return d;
    }

    const uint32_t next = select_arm(layer);
    if (next == kNoArm) {
        const KvTunerDecision d = fallback_decision(
                KvTunerStatus::FallbackLossless, layer, telemetry, quality);
        ++step_;
        return d;
    }

    commit_selection(layer, next);
    if (cooldown_remaining_ > 0) {
        --cooldown_remaining_;
    }
    const KvTunerDecision d = make_decision(
            KvTunerStatus::Ok, true, true, false, "OK", next, layer, telemetry, quality);
    ++step_;
    return d;
}

std::vector<KvArmSnapshot> OnlineKvCompressionTuner::snapshot() const {
    std::vector<KvArmSnapshot> out;
    for (uint32_t layer = 0; layer < layers_.size(); ++layer) {
        const LayerState & L = layers_[layer];
        for (uint32_t arm = 0; arm < L.arms.size(); ++arm) {
            const ArmState & a = L.arms[arm];
            KvArmSnapshot s;
            s.layer = layer;
            s.arm = arm;
            s.config = candidates_[arm];
            s.pulls = a.pulls;
            s.mean_reward = a.mean_reward;
            s.e_value = a.e_value;
            s.safety_breaches = a.safety_breaches;
            s.last_pull_step = a.last_pull_step;
            s.quarantined = arm != lossless_arm_ &&
                    a.e_value < cfg_.e_fallback_threshold &&
                    step_ < a.retry_after_step;
            s.active = L.has_active && L.active_arm == arm;
            out.push_back(s);
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Matched controls
// -----------------------------------------------------------------------------

StaticRungControl::StaticRungControl(KvCompressionConfig fixed)
    : fixed_(fixed) {}

KvTunerDecision StaticRungControl::decide(
        const KvTelemetry & telemetry,
        const KvTunerConfig & cfg,
        uint32_t layer) const {
    KvTunerDecision d;
    d.config = fixed_;
    d.estimate = kv_estimate_cost(fixed_, cfg.shape);
    d.layer = layer;
    d.step = 0;
    d.telemetry_digest = telemetry_digest(telemetry);
    d.config_digest = kv_compression_config_digest(d.config);
    d.execution_class = kv_tuner_execution_class();

    const TelemetryValidation v = validate_telemetry(telemetry, cfg);
    if (!v.ok) {
        d.status = v.status;
        d.reason = v.reason;
        d.allowed = false;
        d.accepted_telemetry = false;
        d.receipt_digest = "sha256:" + sha256_hex(kv_decision_receipt_canonical(d));
        return d;
    }

    const double q = observed_quality(telemetry);
    d.quality_observed = q;
    d.accepted_telemetry = true;
    d.allowed = true;
    if (quality_breach(telemetry, q, cfg)) {
        d.status = KvTunerStatus::RedQualityFloor;
        d.reason = kv_tuner_status_reason(KvTunerStatus::RedQualityFloor);
    } else if (resource_breach(telemetry, cfg) ||
               d.estimate.layer_vram_bytes > cfg.budget.per_layer_vram_bytes) {
        d.status = KvTunerStatus::RedUnsafe;
        d.reason = kv_tuner_status_reason(KvTunerStatus::RedUnsafe);
    } else {
        d.status = KvTunerStatus::Ok;
        d.reason = "OK:static-control";
    }
    d.receipt_digest = "sha256:" + sha256_hex(kv_decision_receipt_canonical(d));
    return d;
}

KvTunerDecision AlwaysLosslessControl::decide(
        const KvTelemetry & telemetry,
        const KvTunerConfig & cfg,
        uint32_t layer) const {
    StaticRungControl control{KvCompressionConfig{}};
    KvTunerDecision d = control.decide(telemetry, cfg, layer);
    if (d.status == KvTunerStatus::Ok) {
        d.reason = "OK:always-lossless";
        d.receipt_digest = "sha256:" + sha256_hex(kv_decision_receipt_canonical(d));
    }
    return d;
}

// -----------------------------------------------------------------------------
// Synthetic closed-loop trace evaluation
// -----------------------------------------------------------------------------

KvTelemetry kv_simulate_telemetry(
        const KvCompressionConfig & cfg,
        const KvWorkloadShape & shape,
        const KvTraceStep & step,
        const KvTunerConfig & tuner_cfg) {
    const KvCostEstimate est = kv_estimate_cost(cfg, shape);
    const double sens = clamp_d(step.attention_sensitivity, 0.0, 1.0);

    KvTelemetry t;
    t.present = true;
    t.sample_count = step.sample_count;
    t.reconstruction_error = clamp_d(est.estimated_error * (1.0 + 2.0 * sens), 0.0, 1.0);
    t.attention_kl = clamp_d(est.estimated_error * (0.5 + sens), 0.0, 1.0);
    t.drift = clamp_d(step.drift_event, 0.0, 1.0);
    t.acceptance = clamp_d(1.0 - 1.5 * est.estimated_error * (0.5 + sens), 0.0, 1.0);
    t.quality_violations = observed_quality(t) < tuner_cfg.quality_floor ? 1u : 0u;
    t.current_vram_bytes = step.vram_base_bytes + est.layer_vram_bytes;
    t.current_latency_us = step.latency_base_us + est.latency_us_per_token;
    return t;
}

namespace {

template <typename DecideFn, typename ActiveFn>
KvRunSummary run_trace(
        const KvTrace & trace,
        const KvTunerConfig & cfg,
        DecideFn decide,
        ActiveFn active) {
    KvRunSummary s;
    std::vector<std::string> seen_configs;
    std::string last_config_digest;
    double quality_sum = 0.0;
    double ratio_sum = 0.0;
    double latency_sum = 0.0;
    uint64_t counted = 0;

    for (const KvTraceStep & step : trace.steps) {
        const KvCompressionConfig current = active(step.layer);
        const KvTelemetry feedback = kv_simulate_telemetry(current, cfg.shape, step, cfg);
        const KvTunerDecision d = decide(feedback, step.layer);

        ++s.steps;
        if (d.accepted_telemetry) ++s.accepted; else ++s.rejected;
        if (d.used_fallback) ++s.fallbacks;
        s.decisions.push_back(d);
        s.final_receipt_digest = d.receipt_digest;

        if (!d.allowed) continue;

        const KvTelemetry executed = kv_simulate_telemetry(d.config, cfg.shape, step, cfg);
        const KvCostEstimate est = kv_estimate_cost(d.config, cfg.shape);
        const double q = observed_quality(executed);

        quality_sum += q;
        ratio_sum += est.compression_ratio;
        latency_sum += executed.current_latency_us;
        ++counted;

        if (q < cfg.quality_floor &&
            d.config.kind != KvCompressionKind::Lossless) {
            ++s.quality_floor_violations;
        }
        if (executed.current_vram_bytes > cfg.budget.global_vram_bytes ||
            est.layer_vram_bytes > cfg.budget.per_layer_vram_bytes) {
            ++s.vram_violations;
        }
        s.peak_global_vram_bytes = std::max(s.peak_global_vram_bytes, executed.current_vram_bytes);

        const std::string digest = kv_compression_config_digest(d.config);
        if (!last_config_digest.empty() && digest != last_config_digest) ++s.switches;
        last_config_digest = digest;
        if (std::find(seen_configs.begin(), seen_configs.end(), digest) == seen_configs.end()) {
            seen_configs.push_back(digest);
        }
    }

    s.distinct_configs = static_cast<uint32_t>(seen_configs.size());
    if (counted > 0) {
        s.mean_quality = quality_sum / static_cast<double>(counted);
        s.mean_compression_ratio = ratio_sum / static_cast<double>(counted);
        s.mean_latency_us = latency_sum / static_cast<double>(counted);
    }
    return s;
}

} // namespace

KvRunSummary kv_run_tuner_trace(OnlineKvCompressionTuner & tuner, const KvTrace & trace) {
    const KvTunerConfig & cfg = tuner.config();
    return run_trace(
            trace, cfg,
            [&tuner](const KvTelemetry & t, uint32_t layer) {
                return tuner.decide(t, layer);
            },
            [&tuner](uint32_t layer) {
                return tuner.active_config(layer);
            });
}

KvRunSummary kv_run_static_trace(
        const StaticRungControl & control,
        const KvTrace & trace,
        const KvTunerConfig & cfg) {
    return run_trace(
            trace, cfg,
            [&control, &cfg](const KvTelemetry & t, uint32_t layer) {
                return control.decide(t, cfg, layer);
            },
            [&control](uint32_t) {
                return control.config();
            });
}

KvRunSummary kv_run_lossless_trace(
        const KvTrace & trace,
        const KvTunerConfig & cfg) {
    AlwaysLosslessControl control;
    return run_trace(
            trace, cfg,
            [&control, &cfg](const KvTelemetry & t, uint32_t layer) {
                return control.decide(t, cfg, layer);
            },
            [](uint32_t) {
                return KvCompressionConfig{};
            });
}

} // namespace kvtune
} // namespace cyber_llama
