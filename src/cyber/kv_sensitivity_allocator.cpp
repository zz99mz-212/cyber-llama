// Deterministic sensitivity-aware mixed-precision / bit-rate allocator for KV
// blocks, layers and heads (R204 prototype).
//
// Classical CPU only: no quantum algorithm, no quantum speedup claim. The
// error curves are caller-supplied models; this file makes no claim about real
// model quality.
//
// Dependencies: C++17 standard library only.

#include "cyber_llama/kv_sensitivity_allocator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace kvsens {

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// -----------------------------------------------------------------------------

namespace {

inline uint32_t rotr32(uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
}

} // namespace

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) {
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
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    auto compress = [&h](const uint8_t * p) {
        uint32_t w[64];
        for (unsigned i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[4u * i]) << 24) |
                   (uint32_t(p[4u * i + 1u]) << 16) |
                   (uint32_t(p[4u * i + 2u]) << 8) |
                   uint32_t(p[4u * i + 3u]);
        }
        for (unsigned i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(w[i - 15u], 7) ^ rotr32(w[i - 15u], 18) ^ (w[i - 15u] >> 3);
            uint32_t s1 = rotr32(w[i - 2u], 17) ^ rotr32(w[i - 2u], 19) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (unsigned i = 0; i < 64; ++i) {
            uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + s1 + ch + K[i] + w[i];
            uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    };

    const size_t full = len / 64u;
    for (size_t i = 0; i < full; ++i) {
        compress(data + i * 64u);
    }

    uint8_t tail[128];
    std::memset(tail, 0, sizeof tail);
    const size_t rem = len % 64u;
    if (rem != 0) {
        std::memcpy(tail, data + full * 64u, rem);
    }
    tail[rem] = 0x80u;
    const size_t tail_len = (rem + 1u + 8u <= 64u) ? 64u : 128u;
    const uint64_t bitlen = uint64_t(len) * 8u;
    for (unsigned i = 0; i < 8; ++i) {
        tail[tail_len - 1u - i] = uint8_t((bitlen >> (8u * i)) & 0xFFu);
    }
    compress(tail);
    if (tail_len == 128u) {
        compress(tail + 64u);
    }

    for (unsigned i = 0; i < 8; ++i) {
        out[4u * i]      = uint8_t((h[i] >> 24) & 0xFFu);
        out[4u * i + 1u] = uint8_t((h[i] >> 16) & 0xFFu);
        out[4u * i + 2u] = uint8_t((h[i] >> 8) & 0xFFu);
        out[4u * i + 3u] = uint8_t(h[i] & 0xFFu);
    }
}

std::string hex_digest(const uint8_t digest[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (unsigned i = 0; i < 32; ++i) {
        out[2u * i]      = kHex[(digest[i] >> 4) & 0x0Fu];
        out[2u * i + 1u]  = kHex[digest[i] & 0x0Fu];
    }
    return out;
}

std::string sha256_hex(const std::string & bytes) {
    uint8_t digest[32];
    sha256_bytes(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), digest);
    return hex_digest(digest);
}

// -----------------------------------------------------------------------------
// Identity, sensitivity, curve
// -----------------------------------------------------------------------------

const char * kv_block_kind_name(KvBlockKind kind) noexcept {
    switch (kind) {
        case KvBlockKind::Key:   return "K";
        case KvBlockKind::Value: return "V";
    }
    return "?";
}

bool operator==(const KvBlockId & a, const KvBlockId & b) noexcept {
    return a.layer == b.layer && a.head == b.head &&
           a.kind == b.kind && a.block == b.block;
}

bool operator!=(const KvBlockId & a, const KvBlockId & b) noexcept {
    return !(a == b);
}

std::string kv_block_id_string(const KvBlockId & id) {
    std::string s = "L" + std::to_string(id.layer);
    s += ".H" + std::to_string(id.head);
    s += ".";
    s += kv_block_kind_name(id.kind);
    s += ".B" + std::to_string(id.block);
    return s;
}

namespace {

double clamp01(double v) noexcept {
    if (!(v > 0.0)) {
        return 0.0; // also maps NaN to 0
    }
    if (v > 1.0) {
        return 1.0;
    }
    return v;
}

} // namespace

double kv_combined_importance(
        const KvSensitivityMetrics & metrics,
        const KvImportanceWeights & weights) noexcept {
    const double sum = weights.attention + weights.query_norm +
                       weights.fisher + weights.salience;
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        return 0.0;
    }
    const double a = clamp01(metrics.attention_mass);
    const double q = metrics.query_norm > 0.0
            ? metrics.query_norm / (1.0 + metrics.query_norm) : 0.0;
    const double f = metrics.fisher_diagonal > 0.0
            ? metrics.fisher_diagonal / (1.0 + metrics.fisher_diagonal) : 0.0;
    const double s = clamp01(metrics.salience);
    const double v = (weights.attention * a + weights.query_norm * q +
                      weights.fisher * f + weights.salience * s) / sum;
    return clamp01(v);
}

bool kv_sensitivity_valid(
        const KvSensitivityMetrics & metrics,
        const char ** reason) noexcept {
    auto set = [reason](const char * r) {
        if (reason) {
            *reason = r;
        }
    };
    if (!std::isfinite(metrics.attention_mass) ||
        !std::isfinite(metrics.query_norm) ||
        !std::isfinite(metrics.fisher_diagonal) ||
        !std::isfinite(metrics.salience)) {
        set("NODATA:non-finite");
        return false;
    }
    if (metrics.attention_mass < 0.0 || metrics.attention_mass > 1.0 ||
        metrics.salience < 0.0 || metrics.salience > 1.0 ||
        metrics.query_norm < 0.0 || metrics.fisher_diagonal < 0.0) {
        set("NODATA:invalid-input");
        return false;
    }
    set("OK");
    return true;
}

const char * kv_error_curve_kind_name(KvErrorCurveKind kind) noexcept {
    switch (kind) {
        case KvErrorCurveKind::Exponential: return "exponential";
        case KvErrorCurveKind::PowerLaw:    return "power-law";
        case KvErrorCurveKind::Tabulated:   return "tabulated";
    }
    return "?";
}

double KvErrorCurve::error_at(double rate) const noexcept {
    if (!std::isfinite(rate)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double r = rate < 0.0 ? 0.0 : rate;
    switch (kind) {
        case KvErrorCurveKind::Exponential: {
            const double v = residual_floor + scale * std::exp(-exponent * r);
            return std::isfinite(v) ? v : std::numeric_limits<double>::max();
        }
        case KvErrorCurveKind::PowerLaw: {
            const double base = r > 1e-9 ? r : 1e-9;
            const double denom = std::pow(base, exponent);
            if (!(denom > 0.0)) {
                return std::numeric_limits<double>::max();
            }
            const double v = residual_floor + scale / denom;
            return std::isfinite(v) ? v : std::numeric_limits<double>::max();
        }
        case KvErrorCurveKind::Tabulated: {
            if (points.empty()) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            if (r <= points.front().rate) {
                return points.front().error;
            }
            if (r >= points.back().rate) {
                return points.back().error;
            }
            for (size_t i = 1; i < points.size(); ++i) {
                if (r <= points[i].rate) {
                    const double span = points[i].rate - points[i - 1u].rate;
                    const double t = span > 0.0 ? (r - points[i - 1u].rate) / span : 0.0;
                    return points[i - 1u].error + t * (points[i].error - points[i - 1u].error);
                }
            }
            return points.back().error;
        }
    }
    return std::numeric_limits<double>::quiet_NaN();
}

bool KvErrorCurve::valid(const char ** reason) const noexcept {
    auto set = [reason](const char * r) {
        if (reason) {
            *reason = r;
        }
    };
    if (!std::isfinite(residual_floor) || !std::isfinite(scale) ||
        !std::isfinite(exponent)) {
        set("NODATA:non-finite");
        return false;
    }
    if (residual_floor < 0.0 || scale < 0.0 || exponent < 0.0) {
        set("NODATA:invalid-input");
        return false;
    }
    if (kind == KvErrorCurveKind::Tabulated) {
        if (points.size() < 2) {
            set("NODATA:invalid-input");
            return false;
        }
        for (size_t i = 0; i < points.size(); ++i) {
            if (!std::isfinite(points[i].rate) || !std::isfinite(points[i].error)) {
                set("NODATA:non-finite");
                return false;
            }
            if (points[i].error < 0.0) {
                set("NODATA:invalid-input");
                return false;
            }
            if (i > 0 && points[i].rate <= points[i - 1u].rate) {
                set("NODATA:invalid-input");
                return false;
            }
        }
    }
    set("OK");
    return true;
}

// -----------------------------------------------------------------------------
// Rate families and configuration
// -----------------------------------------------------------------------------

const char * kv_rate_kind_name(KvRateKind kind) noexcept {
    switch (kind) {
        case KvRateKind::BitRate:    return "bit";
        case KvRateKind::Rank:       return "rank";
        case KvRateKind::TensorRank: return "tensor";
    }
    return "?";
}

const char * kv_alloc_method_name(KvAllocMethod method) noexcept {
    switch (method) {
        case KvAllocMethod::Greedy:       return "greedy";
        case KvAllocMethod::Lagrangian:   return "lagrangian";
        case KvAllocMethod::WaterFilling: return "water-filling";
        case KvAllocMethod::Knapsack:     return "knapsack";
    }
    return "?";
}

bool kv_allocator_config_valid(
        const KvAllocatorConfig & cfg,
        const char ** reason) noexcept {
    auto set = [reason](const char * r) {
        if (reason) {
            *reason = r;
        }
    };
    const double scalars[] = {
        cfg.base_weight, cfg.sensitivity_gain, cfg.sensitive_threshold,
        cfg.weights.attention, cfg.weights.query_norm,
        cfg.weights.fisher, cfg.weights.salience,
    };
    for (double v : scalars) {
        if (!std::isfinite(v)) {
            set("NODATA:non-finite");
            return false;
        }
    }
    if (cfg.base_weight < 0.0 || cfg.sensitivity_gain < 0.0) {
        set("NODATA:invalid-input");
        return false;
    }
    const double wsum = cfg.weights.attention + cfg.weights.query_norm +
                        cfg.weights.fisher + cfg.weights.salience;
    if (cfg.weights.attention < 0.0 || cfg.weights.query_norm < 0.0 ||
        cfg.weights.fisher < 0.0 || cfg.weights.salience < 0.0 ||
        !(wsum > 0.0) || !std::isfinite(wsum)) {
        set("NODATA:invalid-input");
        return false;
    }
    if (cfg.sensitive_threshold < 0.0 || cfg.sensitive_threshold > 1.0 ||
        cfg.sensitive_min_bits > 32u) {
        set("NODATA:invalid-input");
        return false;
    }
    if (cfg.knapsack_max_states == 0 || cfg.knapsack_max_choice_entries == 0) {
        set("NODATA:invalid-input");
        return false;
    }
    for (uint8_t b : cfg.candidate_bits) {
        if (b < 1u || b > 32u) {
            set("NODATA:invalid-input");
            return false;
        }
    }
    for (uint32_t r : cfg.candidate_ranks) {
        if (r == 0) {
            set("NODATA:invalid-input");
            return false;
        }
    }
    for (uint32_t r : cfg.candidate_tensor_ranks) {
        if (r == 0) {
            set("NODATA:invalid-input");
            return false;
        }
    }
    set("OK");
    return true;
}

// -----------------------------------------------------------------------------
// Status and execution class
// -----------------------------------------------------------------------------

const char * kv_alloc_status_reason(KvAllocStatus status) noexcept {
    switch (status) {
        case KvAllocStatus::Ok:                    return "OK";
        case KvAllocStatus::RedImpossibleBudget:   return "RED:impossible-budget";
        case KvAllocStatus::RedConstraintConflict: return "RED:constraint-conflict";
        case KvAllocStatus::NoDataMissing:         return "NODATA:missing-block";
        case KvAllocStatus::NoDataNonFinite:       return "NODATA:non-finite";
        case KvAllocStatus::NoDataInvalid:         return "NODATA:invalid-input";
        case KvAllocStatus::NoDataTampered:        return "NODATA:tampered-receipt";
        case KvAllocStatus::NoDataKnapsackSpace:   return "NODATA:knapsack-space";
    }
    return "NODATA:invalid-input";
}

const char * kv_alloc_execution_class() noexcept {
    return "classical-cpu-deterministic-synthetic";
}

// -----------------------------------------------------------------------------
// Internal preparation
// -----------------------------------------------------------------------------

namespace {

constexpr uint32_t kMaxRungsPerBlock = 4096;

struct Rung {
    KvRateKind kind = KvRateKind::BitRate;
    uint8_t    bits = 0;
    uint32_t   rank = 0;
    uint64_t   bytes = 0;
    double     error = 0.0;
};

struct Prepared {
    const KvBlock * block = nullptr;
    double importance = 0.0;
    double weight = 1.0;
    std::vector<Rung> rungs; // sorted by bytes ascending
};

bool mul_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    *out = a + b;
    return true;
}

template <typename T>
void sort_unique(std::vector<T> & v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

std::vector<uint32_t> walk_range(uint32_t lo, uint32_t hi, uint32_t step) {
    std::vector<uint32_t> out;
    if (step == 0 || lo > hi) {
        return out;
    }
    uint64_t r = lo;
    for (;;) {
        out.push_back(static_cast<uint32_t>(r));
        if (r >= hi) {
            break;
        }
        const uint64_t next = r + step;
        if (next > hi) {
            out.push_back(hi);
            break;
        }
        r = next;
    }
    return out;
}

std::string fmt_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return std::string(buf);
}

KvAllocStatus build_rungs(
        const KvBlock & block,
        const KvAllocatorConfig & cfg,
        double importance,
        std::vector<Rung> & rungs,
        const char ** reason) {
    const KvBlockConstraints & c = block.constraints;
    if (c.min_bits < 1u || c.max_bits < c.min_bits || c.max_bits > 32u) {
        *reason = "NODATA:invalid-input";
        return KvAllocStatus::NoDataInvalid;
    }
    if (c.pinned && (c.pinned_bits < 1u || c.pinned_bits > 32u)) {
        *reason = "NODATA:invalid-input";
        return KvAllocStatus::NoDataInvalid;
    }

    // Bit ladder: per-block ladder, else global ladder, else the full range.
    std::vector<uint8_t> bits;
    if (!c.allowed_bits.empty()) {
        bits = c.allowed_bits;
    } else if (!cfg.candidate_bits.empty()) {
        bits = cfg.candidate_bits;
    } else {
        for (unsigned v = c.min_bits; v <= c.max_bits; ++v) {
            bits.push_back(static_cast<uint8_t>(v));
        }
    }
    std::vector<uint8_t> in_range;
    for (uint8_t v : bits) {
        if (v >= c.min_bits && v <= c.max_bits) {
            in_range.push_back(v);
        }
    }
    bits.swap(in_range);
    sort_unique(bits);
    if (bits.empty()) {
        *reason = "RED:constraint-conflict";
        return KvAllocStatus::RedConstraintConflict;
    }

    if (c.pinned) {
        if (c.pinned_bits < c.min_bits || c.pinned_bits > c.max_bits) {
            *reason = "RED:constraint-conflict";
            return KvAllocStatus::RedConstraintConflict;
        }
        if (!c.allowed_bits.empty() &&
            std::find(c.allowed_bits.begin(), c.allowed_bits.end(), c.pinned_bits) ==
                    c.allowed_bits.end()) {
            *reason = "RED:constraint-conflict";
            return KvAllocStatus::RedConstraintConflict;
        }
        bits.assign(1, c.pinned_bits);
    } else if (cfg.sensitive_min_bits > 0u && importance >= cfg.sensitive_threshold) {
        const uint8_t floor_bits =
                std::min<uint8_t>(cfg.sensitive_min_bits, c.max_bits);
        std::vector<uint8_t> kept;
        for (uint8_t v : bits) {
            if (v >= floor_bits) {
                kept.push_back(v);
            }
        }
        if (kept.empty()) {
            *reason = "RED:constraint-conflict";
            return KvAllocStatus::RedConstraintConflict;
        }
        bits.swap(kept);
    }

    rungs.clear();
    for (uint8_t b : bits) {
        uint64_t product = 0;
        if (!mul_u64(block.elements, b, &product)) {
            *reason = "NODATA:invalid-input";
            return KvAllocStatus::NoDataInvalid;
        }
        uint64_t bytes = product / 8u + ((product % 8u) != 0 ? 1u : 0u);
        if (!add_u64(bytes, block.overhead_bytes, &bytes)) {
            *reason = "NODATA:invalid-input";
            return KvAllocStatus::NoDataInvalid;
        }
        const double err = block.curve.error_at(static_cast<double>(b));
        if (!std::isfinite(err)) {
            *reason = "NODATA:non-finite";
            return KvAllocStatus::NoDataNonFinite;
        }
        Rung rung;
        rung.kind = KvRateKind::BitRate;
        rung.bits = b;
        rung.bytes = bytes;
        rung.error = err;
        rungs.push_back(rung);
    }

    auto add_rank_family = [&](bool enabled, uint32_t lo, uint32_t hi,
                               uint32_t step, uint64_t unit_bytes,
                               const std::vector<uint32_t> & global,
                               KvRateKind kind) -> KvAllocStatus {
        if (!enabled) {
            return KvAllocStatus::Ok;
        }
        if (unit_bytes == 0 || step == 0 || lo > hi) {
            *reason = "RED:constraint-conflict";
            return KvAllocStatus::RedConstraintConflict;
        }
        std::vector<uint32_t> ranks;
        if (!global.empty()) {
            for (uint32_t r : global) {
                if (r >= lo && r <= hi) {
                    ranks.push_back(r);
                }
            }
        } else {
            ranks = walk_range(lo, hi, step);
        }
        sort_unique(ranks);
        if (ranks.size() > kMaxRungsPerBlock) {
            *reason = "NODATA:invalid-input";
            return KvAllocStatus::NoDataInvalid;
        }
        for (uint32_t r : ranks) {
            uint64_t product = 0;
            if (!mul_u64(unit_bytes, r, &product)) {
                *reason = "NODATA:invalid-input";
                return KvAllocStatus::NoDataInvalid;
            }
            uint64_t bytes = 0;
            if (!add_u64(product, block.overhead_bytes, &bytes)) {
                *reason = "NODATA:invalid-input";
                return KvAllocStatus::NoDataInvalid;
            }
            const double err = block.curve.error_at(static_cast<double>(r));
            if (!std::isfinite(err)) {
                *reason = "NODATA:non-finite";
                return KvAllocStatus::NoDataNonFinite;
            }
            Rung rung;
            rung.kind = kind;
            rung.rank = r;
            rung.bytes = bytes;
            rung.error = err;
            rungs.push_back(rung);
        }
        return KvAllocStatus::Ok;
    };

    KvAllocStatus st = add_rank_family(
            c.allow_rank, c.rank_min, c.rank_max, c.rank_step, c.rank_unit_bytes,
            cfg.candidate_ranks, KvRateKind::Rank);
    if (st != KvAllocStatus::Ok) {
        return st;
    }
    st = add_rank_family(
            c.allow_tensor, c.tensor_min, c.tensor_max, c.tensor_step,
            c.tensor_unit_bytes, cfg.candidate_tensor_ranks,
            KvRateKind::TensorRank);
    if (st != KvAllocStatus::Ok) {
        return st;
    }

    // Byte floor/ceiling.
    std::vector<Rung> kept;
    for (const Rung & r : rungs) {
        if (r.bytes < c.min_bytes) {
            continue;
        }
        if (c.max_bytes > 0 && r.bytes > c.max_bytes) {
            continue;
        }
        kept.push_back(r);
    }
    rungs.swap(kept);
    if (rungs.empty()) {
        *reason = "RED:constraint-conflict";
        return KvAllocStatus::RedConstraintConflict;
    }

    // Deterministic order: bytes, then family, bits, rank.
    std::sort(rungs.begin(), rungs.end(), [](const Rung & a, const Rung & b) {
        if (a.bytes != b.bytes) {
            return a.bytes < b.bytes;
        }
        if (a.kind != b.kind) {
            return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
        }
        if (a.bits != b.bits) {
            return a.bits < b.bits;
        }
        return a.rank < b.rank;
    });
    rungs.erase(
            std::unique(rungs.begin(), rungs.end(), [](const Rung & a, const Rung & b) {
                return a.kind == b.kind && a.bits == b.bits && a.rank == b.rank;
            }),
            rungs.end());
    if (rungs.size() > kMaxRungsPerBlock) {
        *reason = "NODATA:invalid-input";
        return KvAllocStatus::NoDataInvalid;
    }
    return KvAllocStatus::Ok;
}

KvAllocStatus prepare_blocks(
        const std::vector<KvBlock> & blocks,
        const KvAllocatorConfig & cfg,
        std::vector<Prepared> & out,
        const char ** reason) {
    out.clear();
    const char * cfg_reason = "OK";
    if (!kv_allocator_config_valid(cfg, &cfg_reason)) {
        *reason = cfg_reason;
        return std::strcmp(cfg_reason, "NODATA:non-finite") == 0
                ? KvAllocStatus::NoDataNonFinite
                : KvAllocStatus::NoDataInvalid;
    }
    if (blocks.empty()) {
        *reason = "NODATA:missing-block";
        return KvAllocStatus::NoDataMissing;
    }

    // Duplicate identities make the receipt ambiguous.
    std::vector<std::string> ids;
    ids.reserve(blocks.size());
    for (const KvBlock & b : blocks) {
        ids.push_back(kv_block_id_string(b.id));
    }
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
        *reason = "NODATA:invalid-input";
        return KvAllocStatus::NoDataInvalid;
    }

    uint64_t total_min = 0;
    for (const KvBlock & b : blocks) {
        if (!b.present) {
            *reason = "NODATA:missing-block";
            return KvAllocStatus::NoDataMissing;
        }
        if (b.elements == 0) {
            *reason = "NODATA:invalid-input";
            return KvAllocStatus::NoDataInvalid;
        }
        const char * sreason = "OK";
        if (!kv_sensitivity_valid(b.sensitivity, &sreason)) {
            *reason = sreason;
            return std::strcmp(sreason, "NODATA:non-finite") == 0
                    ? KvAllocStatus::NoDataNonFinite
                    : KvAllocStatus::NoDataInvalid;
        }
        if (!b.curve.valid(&sreason)) {
            *reason = sreason;
            return std::strcmp(sreason, "NODATA:non-finite") == 0
                    ? KvAllocStatus::NoDataNonFinite
                    : KvAllocStatus::NoDataInvalid;
        }

        Prepared p;
        p.block = &b;
        p.importance = kv_combined_importance(b.sensitivity, cfg.weights);
        p.weight = cfg.base_weight + cfg.sensitivity_gain * p.importance;

        const KvAllocStatus st = build_rungs(b, cfg, p.importance, p.rungs, reason);
        if (st != KvAllocStatus::Ok) {
            return st;
        }
        if (!add_u64(total_min, p.rungs.front().bytes, &total_min)) {
            *reason = "NODATA:invalid-input";
            return KvAllocStatus::NoDataInvalid;
        }
        out.push_back(std::move(p));
    }

    if (total_min > cfg.total_byte_budget) {
        *reason = "RED:impossible-budget";
        return KvAllocStatus::RedImpossibleBudget;
    }
    *reason = "OK";
    return KvAllocStatus::Ok;
}

// -----------------------------------------------------------------------------
// Selection methods
// -----------------------------------------------------------------------------

uint64_t selection_bytes(const std::vector<Prepared> & ps,
                         const std::vector<size_t> & idx) {
    uint64_t total = 0;
    for (size_t i = 0; i < ps.size(); ++i) {
        total += ps[i].rungs[idx[i]].bytes;
    }
    return total;
}

// Upgrades rungs while a strictly positive weighted-error reduction fits.
void greedy_refine(const std::vector<Prepared> & ps,
                   uint64_t budget,
                   std::vector<size_t> & idx) {
    uint64_t used = selection_bytes(ps, idx);
    for (;;) {
        size_t best_block = 0;
        size_t best_rung = 0;
        double best_score = 0.0;
        bool have = false;
        for (size_t i = 0; i < ps.size(); ++i) {
            const Rung & cur = ps[i].rungs[idx[i]];
            const double cur_we = ps[i].weight * cur.error;
            for (size_t r = idx[i] + 1; r < ps[i].rungs.size(); ++r) {
                const Rung & cand = ps[i].rungs[r];
                if (cand.bytes <= cur.bytes) {
                    continue;
                }
                const uint64_t cost = cand.bytes - cur.bytes;
                if (cost > budget - used) {
                    continue;
                }
                const double gain = cur_we - ps[i].weight * cand.error;
                if (!(gain > 0.0)) {
                    continue;
                }
                const double score = gain / static_cast<double>(cost);
                if (!have || score > best_score) {
                    have = true;
                    best_block = i;
                    best_rung = r;
                    best_score = score;
                }
            }
        }
        if (!have) {
            break;
        }
        used = used - ps[best_block].rungs[idx[best_block]].bytes +
               ps[best_block].rungs[best_rung].bytes;
        idx[best_block] = best_rung;
    }
}

std::vector<size_t> select_greedy(const std::vector<Prepared> & ps,
                                  uint64_t budget) {
    std::vector<size_t> idx(ps.size(), 0);
    greedy_refine(ps, budget, idx);
    return idx;
}

std::vector<size_t> select_at_lambda(const std::vector<Prepared> & ps,
                                    double lambda) {
    std::vector<size_t> idx(ps.size(), 0);
    for (size_t i = 0; i < ps.size(); ++i) {
        double best = std::numeric_limits<double>::infinity();
        size_t best_r = 0;
        for (size_t r = 0; r < ps[i].rungs.size(); ++r) {
            const Rung & rung = ps[i].rungs[r];
            const double penalty = rung.bytes == 0
                    ? 0.0 : lambda * static_cast<double>(rung.bytes);
            const double value = ps[i].weight * rung.error + penalty;
            if (value < best) { // rungs are ascending by bytes: keep the cheapest on ties
                best = value;
                best_r = r;
            }
        }
        idx[i] = best_r;
    }
    return idx;
}

std::vector<size_t> select_lagrangian(const std::vector<Prepared> & ps,
                                     uint64_t budget) {
    auto bytes_at = [&ps](double lambda) {
        return selection_bytes(ps, select_at_lambda(ps, lambda));
    };
    double lo = 0.0;
    double hi = 1.0;
    for (unsigned it = 0; it < 2000 && bytes_at(hi) > budget; ++it) {
        lo = hi;
        hi *= 2.0;
        if (!std::isfinite(hi)) {
            hi = 1e300;
            break;
        }
    }
    if (bytes_at(hi) > budget) {
        std::vector<size_t> idx(ps.size(), 0);
        greedy_refine(ps, budget, idx);
        return idx;
    }
    for (unsigned it = 0; it < 100; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (bytes_at(mid) > budget) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    std::vector<size_t> idx = select_at_lambda(ps, hi);
    greedy_refine(ps, budget, idx);
    return idx;
}

std::vector<size_t> select_waterfill(const std::vector<Prepared> & ps,
                                    uint64_t budget) {
    const size_t n = ps.size();
    std::vector<size_t> idx(n, 0);
    const uint64_t used_min = selection_bytes(ps, idx);
    const uint64_t remaining = budget - used_min;

    double total_w = 0.0;
    for (const Prepared & p : ps) {
        total_w += p.weight;
    }
    for (size_t i = 0; i < n; ++i) {
        const double share = total_w > 0.0
                ? static_cast<double>(remaining) * ps[i].weight / total_w
                : static_cast<double>(remaining) / static_cast<double>(n);
        const double target_d = static_cast<double>(ps[i].rungs.front().bytes) +
                                std::floor(share);
        const uint64_t target = target_d >= static_cast<double>(
                std::numeric_limits<uint64_t>::max())
                ? std::numeric_limits<uint64_t>::max()
                : static_cast<uint64_t>(target_d);
        size_t r = 0;
        for (size_t j = 0; j < ps[i].rungs.size(); ++j) {
            if (ps[i].rungs[j].bytes <= target) {
                r = j;
            } else {
                break;
            }
        }
        idx[i] = r;
    }
    greedy_refine(ps, budget, idx);
    return idx;
}

uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    while (b != 0) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

KvAllocStatus select_knapsack(const std::vector<Prepared> & ps,
                              uint64_t budget,
                              const KvAllocatorConfig & cfg,
                              std::vector<size_t> & out,
                              const char ** reason) {
    const size_t n = ps.size();
    out.assign(n, 0);
    const uint64_t base = selection_bytes(ps, out);
    const uint64_t capacity = budget - base;

    uint64_t step = 0;
    for (const Prepared & p : ps) {
        for (size_t r = 1; r < p.rungs.size(); ++r) {
            step = gcd_u64(step, p.rungs[r].bytes - p.rungs[0].bytes);
        }
    }
    if (step == 0) {
        return KvAllocStatus::Ok; // every block has a single rung
    }
    const uint64_t states64 = capacity / step + 1u;
    if (states64 > cfg.knapsack_max_states ||
        (states64 != 0 && static_cast<uint64_t>(n) >
                cfg.knapsack_max_choice_entries / states64)) {
        *reason = "NODATA:knapsack-space";
        return KvAllocStatus::NoDataKnapsackSpace;
    }
    const size_t states = static_cast<size_t>(states64);

    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> dp(states, neg_inf);
    std::vector<double> next(states, neg_inf);
    dp[0] = 0.0;

    std::vector<uint16_t> choice(n * states, 0xFFFFu);
    std::vector<uint32_t> parent(n * states, 0u);

    for (size_t b = 0; b < n; ++b) {
        std::fill(next.begin(), next.end(), neg_inf);
        const double base_err = ps[b].weight * ps[b].rungs[0].error;
        for (size_t s = 0; s < states; ++s) {
            if (dp[s] == neg_inf) {
                continue;
            }
            for (size_t r = 0; r < ps[b].rungs.size(); ++r) {
                const uint64_t extra = ps[b].rungs[r].bytes - ps[b].rungs[0].bytes;
                const uint64_t ns64 = static_cast<uint64_t>(s) + extra / step;
                if (ns64 >= states64) {
                    continue;
                }
                const size_t ns = static_cast<size_t>(ns64);
                const double gain = base_err - ps[b].weight * ps[b].rungs[r].error;
                const double value = dp[s] + gain;
                if (value > next[ns]) {
                    next[ns] = value;
                    choice[b * states + ns] = static_cast<uint16_t>(r);
                    parent[b * states + ns] = static_cast<uint32_t>(s);
                }
            }
        }
        dp.swap(next);
    }

    size_t best_s = 0;
    double best = neg_inf;
    for (size_t s = 0; s < states; ++s) {
        if (dp[s] > best) {
            best = dp[s];
            best_s = s;
        }
    }
    size_t s = best_s;
    for (size_t b = n; b-- > 0;) {
        const uint16_t r = choice[b * states + s];
        out[b] = (r == 0xFFFFu) ? 0u : static_cast<size_t>(r);
        s = parent[b * states + s];
    }
    return KvAllocStatus::Ok;
}

// -----------------------------------------------------------------------------
// Plan construction
// -----------------------------------------------------------------------------

KvAllocPlan error_plan(const KvAllocatorConfig & cfg,
                       KvAllocStatus status,
                       const char * reason,
                       size_t block_count) {
    KvAllocPlan plan;
    plan.status = status;
    plan.reason = reason != nullptr ? reason : kv_alloc_status_reason(status);
    plan.byte_budget = cfg.total_byte_budget;
    plan.blocks = static_cast<uint32_t>(block_count);
    plan.execution_class = kv_alloc_execution_class();
    plan.plan_digest = sha256_hex(kv_alloc_plan_canonical(plan));
    plan.receipt_digest = sha256_hex(
            kv_alloc_plan_canonical(plan) + "plan_digest=" + plan.plan_digest + "\n");
    return plan;
}

KvAllocPlan finalize_plan(
        const std::vector<Prepared> & ps,
        const std::vector<size_t> & idx,
        const KvAllocatorConfig & cfg,
        KvAllocStatus status,
        const char * reason) {
    KvAllocPlan plan;
    plan.status = status;
    plan.reason = reason != nullptr ? reason : kv_alloc_status_reason(status);
    plan.byte_budget = cfg.total_byte_budget;
    plan.blocks = static_cast<uint32_t>(ps.size());
    plan.execution_class = kv_alloc_execution_class();

    for (size_t i = 0; i < ps.size(); ++i) {
        const Rung & r = ps[i].rungs[idx[i]];
        KvBlockAllocation a;
        a.id = ps[i].block->id;
        a.kind = r.kind;
        a.bits = r.bits;
        a.rank = r.rank;
        a.bytes = r.bytes;
        a.error = r.error;
        a.importance = ps[i].importance;
        a.weight = ps[i].weight;
        a.weighted_error = ps[i].weight * r.error;
        a.pinned = ps[i].block->constraints.pinned;
        plan.allocations.push_back(a);

        plan.total_bytes += r.bytes;
        plan.total_elements += ps[i].block->elements;
        plan.total_error += r.error;
        plan.total_weighted_error += a.weighted_error;
    }
    if (plan.total_elements > 0) {
        plan.mean_effective_bits =
                8.0 * static_cast<double>(plan.total_bytes) /
                static_cast<double>(plan.total_elements);
    }
    plan.plan_digest = sha256_hex(kv_alloc_plan_canonical(plan));
    plan.receipt_digest = sha256_hex(
            kv_alloc_plan_canonical(plan) + "plan_digest=" + plan.plan_digest + "\n");
    return plan;
}

size_t find_rung_by_bits(const std::vector<Rung> & rungs, uint8_t bits) {
    for (size_t r = 0; r < rungs.size(); ++r) {
        if (rungs[r].kind == KvRateKind::BitRate && rungs[r].bits == bits) {
            return r;
        }
    }
    return 0;
}

} // namespace

// -----------------------------------------------------------------------------
// Canonical plan / receipt
// -----------------------------------------------------------------------------

std::string kv_alloc_plan_canonical(const KvAllocPlan & plan) {
    std::string s;
    s += "kv-alloc-plan-v1\n";
    s += "status=";
    s += plan.reason != nullptr ? plan.reason : "NODATA:invalid-input";
    s += "\n";
    s += "budget=" + std::to_string(plan.byte_budget) + "\n";
    s += "total_bytes=" + std::to_string(plan.total_bytes) + "\n";
    s += "total_elements=" + std::to_string(plan.total_elements) + "\n";
    s += "blocks=" + std::to_string(plan.blocks) + "\n";
    s += "total_error=" + fmt_double(plan.total_error) + "\n";
    s += "total_weighted_error=" + fmt_double(plan.total_weighted_error) + "\n";
    s += "mean_effective_bits=" + fmt_double(plan.mean_effective_bits) + "\n";
    s += "execution_class=";
    s += plan.execution_class != nullptr
            ? plan.execution_class : kv_alloc_execution_class();
    s += "\n";
    for (const KvBlockAllocation & a : plan.allocations) {
        s += "block=" + kv_block_id_string(a.id);
        s += "|kind=";
        s += kv_rate_kind_name(a.kind);
        s += "|bits=" + std::to_string(a.bits);
        s += "|rank=" + std::to_string(a.rank);
        s += "|bytes=" + std::to_string(a.bytes);
        s += "|error=" + fmt_double(a.error);
        s += "|importance=" + fmt_double(a.importance);
        s += "|weight=" + fmt_double(a.weight);
        s += "|pinned=";
        s += a.pinned ? "1" : "0";
        s += "\n";
    }
    return s;
}

bool kv_verify_alloc_receipt(const KvAllocPlan & plan) {
    const std::string base = kv_alloc_plan_canonical(plan);
    const std::string plan_digest = sha256_hex(base);
    if (plan.plan_digest != plan_digest) {
        return false;
    }
    const std::string receipt =
            base + "plan_digest=" + plan_digest + "\n";
    return plan.receipt_digest == sha256_hex(receipt);
}

KvAllocStatus kv_alloc_integrity_status(const KvAllocPlan & plan) {
    return kv_verify_alloc_receipt(plan)
            ? KvAllocStatus::Ok : KvAllocStatus::NoDataTampered;
}

// -----------------------------------------------------------------------------
// Allocation entry points
// -----------------------------------------------------------------------------

KvAllocPlan kv_allocate(
        const std::vector<KvBlock> & blocks,
        const KvAllocatorConfig & cfg) {
    std::vector<Prepared> ps;
    const char * reason = "OK";
    KvAllocStatus st = prepare_blocks(blocks, cfg, ps, &reason);
    if (st != KvAllocStatus::Ok) {
        return error_plan(cfg, st, reason, blocks.size());
    }

    std::vector<size_t> idx;
    switch (cfg.method) {
        case KvAllocMethod::Greedy:
            idx = select_greedy(ps, cfg.total_byte_budget);
            break;
        case KvAllocMethod::Lagrangian:
            idx = select_lagrangian(ps, cfg.total_byte_budget);
            break;
        case KvAllocMethod::WaterFilling:
            idx = select_waterfill(ps, cfg.total_byte_budget);
            break;
        case KvAllocMethod::Knapsack:
            st = select_knapsack(ps, cfg.total_byte_budget, cfg, idx, &reason);
            if (st != KvAllocStatus::Ok) {
                return error_plan(cfg, st, reason, blocks.size());
            }
            break;
    }
    return finalize_plan(ps, idx, cfg, KvAllocStatus::Ok, "OK");
}

KvAllocPlan kv_allocate_uniform(
        const std::vector<KvBlock> & blocks,
        const KvAllocatorConfig & cfg) {
    std::vector<Prepared> ps;
    const char * reason = "OK";
    KvAllocStatus st = prepare_blocks(blocks, cfg, ps, &reason);
    if (st != KvAllocStatus::Ok) {
        return error_plan(cfg, st, reason, blocks.size());
    }

    const size_t n = ps.size();
    std::vector<size_t> idx(n, 0);

    std::vector<uint8_t> common;
    bool first = true;
    for (const Prepared & p : ps) {
        if (p.block->constraints.pinned) {
            continue;
        }
        std::vector<uint8_t> own;
        for (const Rung & r : p.rungs) {
            if (r.kind == KvRateKind::BitRate) {
                own.push_back(r.bits);
            }
        }
        sort_unique(own);
        if (first) {
            common = own;
            first = false;
        } else {
            std::vector<uint8_t> keep;
            for (uint8_t b : common) {
                if (std::find(own.begin(), own.end(), b) != own.end()) {
                    keep.push_back(b);
                }
            }
            common.swap(keep);
        }
    }

    if (first) { // every block is pinned
        return finalize_plan(ps, idx, cfg, KvAllocStatus::Ok, "OK");
    }
    if (common.empty()) {
        return error_plan(cfg, KvAllocStatus::NoDataInvalid,
                          "NODATA:uniform-no-common-rate", n);
    }
    std::sort(common.begin(), common.end(),
              [](uint8_t a, uint8_t b) { return a > b; });

    auto total_at = [&ps](uint8_t bits) {
        uint64_t total = 0;
        for (const Prepared & p : ps) {
            if (p.block->constraints.pinned) {
                total += p.rungs.front().bytes;
            } else {
                total += p.rungs[find_rung_by_bits(p.rungs, bits)].bytes;
            }
        }
        return total;
    };

    uint8_t chosen = common.back();
    bool found = false;
    for (uint8_t b : common) {
        if (total_at(b) <= cfg.total_byte_budget) {
            chosen = b;
            found = true;
            break;
        }
    }
    if (!found && total_at(chosen) > cfg.total_byte_budget) {
        return error_plan(cfg, KvAllocStatus::RedImpossibleBudget,
                          "RED:uniform-budget", n);
    }
    for (size_t i = 0; i < n; ++i) {
        if (!ps[i].block->constraints.pinned) {
            idx[i] = find_rung_by_bits(ps[i].rungs, chosen);
        }
    }
    return finalize_plan(ps, idx, cfg, KvAllocStatus::Ok, "OK");
}

KvAllocPlan kv_allocate_random(
        const std::vector<KvBlock> & blocks,
        const KvAllocatorConfig & cfg) {
    std::vector<Prepared> ps;
    const char * reason = "OK";
    KvAllocStatus st = prepare_blocks(blocks, cfg, ps, &reason);
    if (st != KvAllocStatus::Ok) {
        return error_plan(cfg, st, reason, blocks.size());
    }

    const size_t n = ps.size();
    std::vector<size_t> idx(n, 0);
    uint64_t used = selection_bytes(ps, idx);

    uint64_t rng = cfg.seed != 0 ? cfg.seed : 0x9E3779B97F4A7C15ULL;
    auto next = [&rng]() {
        rng += 0x9E3779B97F4A7C15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    for (size_t i = n; i > 1; --i) {
        const size_t j = static_cast<size_t>(next() % i);
        std::swap(order[i - 1], order[j]);
    }

    for (size_t i : order) {
        const uint64_t available =
                cfg.total_byte_budget - (used - ps[i].rungs[idx[i]].bytes);
        std::vector<size_t> fit;
        for (size_t r = 0; r < ps[i].rungs.size(); ++r) {
            if (ps[i].rungs[r].bytes <= available) {
                fit.push_back(r);
            }
        }
        if (!fit.empty()) {
            const size_t pick = fit[static_cast<size_t>(next() % fit.size())];
            used = used - ps[i].rungs[idx[i]].bytes + ps[i].rungs[pick].bytes;
            idx[i] = pick;
        }
    }
    return finalize_plan(ps, idx, cfg, KvAllocStatus::Ok, "OK");
}

// -----------------------------------------------------------------------------
// Comparison
// -----------------------------------------------------------------------------

KvAllocComparison kv_compare_allocations(
        const KvAllocPlan & alloc,
        const KvAllocPlan & uniform,
        const KvAllocPlan & random) {
    KvAllocComparison cmp;
    if (alloc.status != KvAllocStatus::Ok ||
        uniform.status != KvAllocStatus::Ok ||
        random.status != KvAllocStatus::Ok) {
        cmp.reason = "NODATA:not-comparable";
        return cmp;
    }
    if (alloc.allocations.size() != uniform.allocations.size() ||
        alloc.allocations.size() != random.allocations.size()) {
        cmp.reason = "NODATA:not-comparable";
        return cmp;
    }
    for (size_t i = 0; i < alloc.allocations.size(); ++i) {
        if (alloc.allocations[i].id != uniform.allocations[i].id ||
            alloc.allocations[i].id != random.allocations[i].id) {
            cmp.reason = "NODATA:not-comparable";
            return cmp;
        }
    }

    cmp.comparable = true;
    cmp.reason = "OK";
    cmp.weighted_error_alloc = alloc.total_weighted_error;
    cmp.weighted_error_uniform = uniform.total_weighted_error;
    cmp.weighted_error_random = random.total_weighted_error;
    cmp.bytes_alloc = alloc.total_bytes;
    cmp.bytes_uniform = uniform.total_bytes;
    cmp.bytes_random = random.total_bytes;

    auto ratio = [](double a, double b) {
        if (b > 0.0) {
            return a / b;
        }
        return a == b ? 1.0 : 0.0;
    };
    cmp.alloc_vs_uniform_ratio = ratio(cmp.weighted_error_alloc, cmp.weighted_error_uniform);
    cmp.alloc_vs_random_ratio = ratio(cmp.weighted_error_alloc, cmp.weighted_error_random);
    cmp.alloc_beats_uniform =
            cmp.weighted_error_alloc < cmp.weighted_error_uniform;
    cmp.alloc_beats_random =
            cmp.weighted_error_alloc < cmp.weighted_error_random;
    return cmp;
}

} // namespace kvsens
} // namespace cyber_llama
