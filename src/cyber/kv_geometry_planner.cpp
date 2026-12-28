// Latent-geometry-aware KV compression planner (R226 prototype).
//
// Deterministic classical CPU code over a synthetic error model. The latent
// geometry is a mathematical index and invariant layer, not physical
// spacetime. No quantum algorithm, quantum speedup or hardware claim is made.
//
// Dependencies: C++17 standard library only.

#include "cyber_llama/kv_geometry_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvgeom {

namespace {

constexpr double kPi = 3.14159265358979323846;

double clamp01(double v) {
    if (!(v > 0.0)) {
        return 0.0;
    }
    if (v > 1.0) {
        return 1.0;
    }
    return v;
}

bool finite(double v) {
    return std::isfinite(v);
}

std::string format_double(double v) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string format_u64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llu",
                  static_cast<unsigned long long>(v));
    return std::string(buf);
}

bool error_close(double a, double b, double tolerance) {
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= tolerance * scale;
}

double safe_ratio(double value, double reference) {
    if (reference > 0.0) {
        return value / reference;
    }
    return value <= 0.0 ? 1.0 : std::numeric_limits<double>::infinity();
}

// -----------------------------------------------------------------------------
// SHA-256 compression (FIPS 180-4)
// -----------------------------------------------------------------------------

uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    static const uint32_t kRound[64] = {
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
        const uint8_t * p = block + 4u * i;
        w[i] = (static_cast<uint32_t>(p[0]) << 24) |
               (static_cast<uint32_t>(p[1]) << 16) |
               (static_cast<uint32_t>(p[2]) << 8) |
               static_cast<uint32_t>(p[3]);
    }
    for (uint32_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];

    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + kRound[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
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

// -----------------------------------------------------------------------------
// Small deterministic helpers
// -----------------------------------------------------------------------------

bool checked_mul_add(uint64_t a, uint64_t b, uint64_t add, uint64_t & out) {
    if (b != 0 && a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    const uint64_t product = a * b;
    if (product > std::numeric_limits<uint64_t>::max() - add) {
        return false;
    }
    out = product + add;
    return true;
}

bool bit_rung_bytes(const KvGeomUnit & unit, uint64_t bits, uint64_t & out) {
    if (bits != 0 && unit.elements > (std::numeric_limits<uint64_t>::max() - 7) / bits) {
        return false;
    }
    const uint64_t raw_bits = unit.elements * bits;
    const uint64_t bytes = (raw_bits + 7) / 8;
    if (bytes > std::numeric_limits<uint64_t>::max() - unit.overhead_bytes) {
        return false;
    }
    out = bytes + unit.overhead_bytes;
    return true;
}

bool rank_rung_bytes(const KvGeomUnit & unit, uint64_t unit_bytes, uint64_t rank,
                     uint64_t & out) {
    return checked_mul_add(rank, unit_bytes, unit.overhead_bytes, out);
}

bool raw_rung_bytes(const KvGeomUnit & unit, uint32_t raw_bits, uint64_t & out) {
    return bit_rung_bytes(unit, raw_bits, out);
}

KvGeomStatus invalid_plan_reason(const KvGeomStatus status, const char *& reason) {
    reason = kv_geom_status_reason(status);
    return status;
}

KvGeomStatus status_for_reason(const char * reason, KvGeomStatus fallback) {
    if (reason == nullptr) {
        return fallback;
    }
    if (std::strncmp(reason, "RED:", 4) == 0) {
        return std::strcmp(reason, "RED:impossible-budget") == 0
                       ? KvGeomStatus::RedImpossibleBudget
                       : KvGeomStatus::RedConstraintConflict;
    }
    if (std::strcmp(reason, "NODATA:non-finite") == 0) {
        return KvGeomStatus::NoDataNonFinite;
    }
    if (std::strcmp(reason, "NODATA:missing-geometry") == 0 ||
        std::strcmp(reason, "NODATA:missing-unit") == 0) {
        return KvGeomStatus::NoDataMissing;
    }
    if (std::strcmp(reason, "NODATA:oversized") == 0) {
        return KvGeomStatus::NoDataOversized;
    }
    return fallback;
}

// -----------------------------------------------------------------------------
// Derived geometry helpers
// -----------------------------------------------------------------------------

double covariance_energy(const std::vector<double> & eigenvalues) {
    double energy = 0.0;
    for (double value : eigenvalues) {
        energy += value;
    }
    return energy;
}

double rank_residual(uint32_t rank, const KvGeomLatentSignature & sig,
                     const KvGeomDerivedMetrics & metrics) {
    double residual = 1.0;
    if (!sig.covariance_eigenvalues.empty()) {
        const double energy = covariance_energy(sig.covariance_eigenvalues);
        double kept = 0.0;
        for (uint32_t i = 0; i < rank && i < sig.covariance_eigenvalues.size(); ++i) {
            kept += sig.covariance_eigenvalues[i];
        }
        residual = energy > 0.0 ? 1.0 - kept / energy : 1.0;
    } else {
        const double effective = std::max(metrics.effective_rank, 1e-9);
        residual = std::exp(-static_cast<double>(rank) / effective);
    }
    return clamp01(residual);
}

// The synthetic error model is deliberately simple and classical:
//   - bit-rate error is the normalized scalar-quantization distortion,
//   - rank / tensor-rank error is the residual spectral energy fraction.
// Latent geometry then enters the *allocation* through the importance
// weights, not through a hidden coupling in the error curves.
double bit_error(uint32_t bits, const KvGeomDerivedMetrics &) {
    return clamp01(std::pow(2.0, -2.0 * static_cast<double>(bits)));
}

double rank_error(uint32_t rank, const KvGeomLatentSignature & sig,
                  const KvGeomDerivedMetrics & metrics) {
    return clamp01(rank_residual(rank, sig, metrics));
}

double tensor_error(uint32_t rank, const KvGeomLatentSignature & sig,
                    const KvGeomDerivedMetrics & metrics) {
    const uint32_t equivalent_rank = std::max<uint32_t>(1u, rank * 2u);
    return clamp01(1.1 * rank_residual(equivalent_rank, sig, metrics));
}

// -----------------------------------------------------------------------------
// Validation
// -----------------------------------------------------------------------------

KvGeomStatus constraints_status(const KvGeomUnitConstraints & c, const char *& reason) {
    if (c.max_bits > 64) {
        return invalid_plan_reason(KvGeomStatus::NoDataInvalid, reason);
    }
    if (c.min_bits > c.max_bits) {
        return invalid_plan_reason(KvGeomStatus::RedConstraintConflict, reason);
    }
    for (uint8_t bits : c.allowed_bits) {
        if (bits > 64) {
            return invalid_plan_reason(KvGeomStatus::NoDataInvalid, reason);
        }
    }
    if (c.min_bytes != 0 && c.max_bytes != 0 && c.min_bytes > c.max_bytes) {
        return invalid_plan_reason(KvGeomStatus::RedConstraintConflict, reason);
    }
    if (c.allow_rank &&
        (c.rank_min == 0 || c.rank_max < c.rank_min || c.rank_step == 0 ||
         c.rank_unit_bytes == 0)) {
        return invalid_plan_reason(KvGeomStatus::RedConstraintConflict, reason);
    }
    if (c.allow_tensor &&
        (c.tensor_min == 0 || c.tensor_max < c.tensor_min || c.tensor_step == 0 ||
         c.tensor_unit_bytes == 0)) {
        return invalid_plan_reason(KvGeomStatus::RedConstraintConflict, reason);
    }
    if (c.require_lossless && !c.allow_lossless) {
        return invalid_plan_reason(KvGeomStatus::RedConstraintConflict, reason);
    }
    if (c.pinned) {
        switch (c.pinned_kind) {
        case KvGeomRateKind::BitRate:
            if (c.pinned_bits < c.min_bits || c.pinned_bits > c.max_bits ||
                c.pinned_bits == 0) {
                return invalid_plan_reason(KvGeomStatus::RedConstraintConflict, reason);
            }
            break;
        case KvGeomRateKind::Rank:
            if (!c.allow_rank || c.pinned_rank < c.rank_min ||
                c.pinned_rank > c.rank_max) {
                return invalid_plan_reason(KvGeomStatus::RedConstraintConflict, reason);
            }
            break;
        case KvGeomRateKind::TensorRank:
            if (!c.allow_tensor || c.pinned_rank < c.tensor_min ||
                c.pinned_rank > c.tensor_max) {
                return invalid_plan_reason(KvGeomStatus::RedConstraintConflict, reason);
            }
            break;
        case KvGeomRateKind::Lossless:
            if (!c.allow_lossless) {
                return invalid_plan_reason(KvGeomStatus::RedConstraintConflict, reason);
            }
            break;
        }
    }
    return KvGeomStatus::Ok;
}

// -----------------------------------------------------------------------------
// Unit base preparation
// -----------------------------------------------------------------------------

struct UnitBase {
    const KvGeomUnit * unit = nullptr;
    KvGeomDerivedMetrics metrics{};
    double true_importance = 0.0;
    double importance = 0.0;
    double weight = 0.0;
    bool protected_unit = false;
};

struct Prepared {
    KvGeomStatus status = KvGeomStatus::Ok;
    const char * reason = "OK";
    std::vector<UnitBase> units;
    uint64_t raw_bytes = 0;
    uint64_t total_elements = 0;
    uint64_t budget = 0;
    bool informative = false;
    double weight_sum = 0.0;
};

uint64_t effective_budget(const KvGeomPlannerConfig & cfg, uint64_t raw_bytes) {
    uint64_t budget = cfg.total_byte_budget;
    if (cfg.target_compression_ratio > 0.0) {
        const double derived = std::floor(static_cast<double>(raw_bytes) /
                                          cfg.target_compression_ratio);
        uint64_t ratio_budget = 0;
        if (derived >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
            ratio_budget = std::numeric_limits<uint64_t>::max();
        } else if (derived > 0.0) {
            ratio_budget = static_cast<uint64_t>(derived);
        }
        if (budget == 0 || ratio_budget < budget) {
            budget = ratio_budget;
        }
    }
    return budget;
}

Prepared prepare(const std::vector<KvGeomUnit> & units,
                 const KvGeomPlannerConfig & cfg, bool blind) {
    Prepared prep;
    if (units.empty()) {
        prep.status = KvGeomStatus::NoDataEmpty;
        prep.reason = kv_geom_status_reason(prep.status);
        return prep;
    }
    if (!kv_geom_config_valid(cfg, &prep.reason)) {
        prep.status = status_for_reason(prep.reason, KvGeomStatus::NoDataInvalid);
        return prep;
    }
    if (units.size() > cfg.max_units) {
        prep.status = KvGeomStatus::NoDataOversized;
        prep.reason = kv_geom_status_reason(prep.status);
        return prep;
    }

    std::set<std::string> seen_ids;
    for (const KvGeomUnit & unit : units) {
        const std::string id = kv_geom_unit_id_string(unit.id);
        if (!seen_ids.insert(id).second) {
            prep.status = KvGeomStatus::NoDataInvalid;
            prep.reason = kv_geom_status_reason(prep.status);
            return prep;
        }
        if (!unit.present) {
            prep.status = KvGeomStatus::NoDataMissing;
            prep.reason = kv_geom_status_reason(prep.status);
            return prep;
        }
        if (unit.elements == 0) {
            prep.status = KvGeomStatus::NoDataInvalid;
            prep.reason = kv_geom_status_reason(prep.status);
            return prep;
        }

        const char * reason = nullptr;
        if (!kv_geom_signature_valid(unit.geometry, &reason)) {
            prep.status = status_for_reason(reason, KvGeomStatus::NoDataInvalid);
            prep.reason = reason != nullptr ? reason : kv_geom_status_reason(prep.status);
            return prep;
        }

        const KvGeomStatus constraint = constraints_status(unit.constraints, reason);
        if (constraint != KvGeomStatus::Ok) {
            prep.status = constraint;
            prep.reason = reason != nullptr ? reason : kv_geom_status_reason(constraint);
            return prep;
        }

        uint64_t raw = 0;
        if (!raw_rung_bytes(unit, cfg.raw_bits_per_element, raw)) {
            prep.status = KvGeomStatus::NoDataOversized;
            prep.reason = kv_geom_status_reason(prep.status);
            return prep;
        }
        if (prep.raw_bytes > std::numeric_limits<uint64_t>::max() - raw ||
            prep.total_elements > std::numeric_limits<uint64_t>::max() - unit.elements) {
            prep.status = KvGeomStatus::NoDataOversized;
            prep.reason = kv_geom_status_reason(prep.status);
            return prep;
        }
        prep.raw_bytes += raw;
        prep.total_elements += unit.elements;

        UnitBase base;
        base.unit = &unit;
        if (!kv_geom_derive_metrics(unit.geometry, base.metrics, &reason)) {
            prep.status = KvGeomStatus::NoDataInvalid;
            prep.reason = reason != nullptr ? reason : kv_geom_status_reason(prep.status);
            return prep;
        }
        base.true_importance = kv_geom_importance(base.metrics, cfg.weights);
        base.importance = blind ? 0.0 : base.true_importance;
        base.weight = cfg.base_weight +
                      (blind ? 0.0 : cfg.importance_gain * base.importance);
        if (!(base.weight > 0.0)) {
            prep.status = KvGeomStatus::NoDataInvalid;
            prep.reason = kv_geom_status_reason(prep.status);
            return prep;
        }
        base.protected_unit = unit.attention_critical ||
                              base.true_importance >= cfg.sensitive_threshold;
        prep.weight_sum += base.weight;
        prep.units.push_back(base);
    }

    if (!(prep.weight_sum > 0.0)) {
        prep.status = KvGeomStatus::NoDataInvalid;
        prep.reason = kv_geom_status_reason(prep.status);
        return prep;
    }

    if (!blind) {
        double lo = std::numeric_limits<double>::infinity();
        double hi = -std::numeric_limits<double>::infinity();
        for (const UnitBase & base : prep.units) {
            lo = std::min(lo, base.true_importance);
            hi = std::max(hi, base.true_importance);
        }
        prep.informative = (hi - lo) > cfg.isotropic_spread_threshold;
    }

    prep.budget = effective_budget(cfg, prep.raw_bytes);
    if (prep.budget == 0) {
        prep.status = KvGeomStatus::RedImpossibleBudget;
        prep.reason = kv_geom_status_reason(prep.status);
        return prep;
    }
    return prep;
}

// -----------------------------------------------------------------------------
// Feasible rung construction
// -----------------------------------------------------------------------------

struct Rung {
    KvGeomRateKind kind = KvGeomRateKind::BitRate;
    uint8_t bits = 0;
    uint32_t rank = 0;
    uint64_t bytes = 0;
    double error = 0.0;
};

struct UnitRungs {
    std::vector<Rung> rungs; // Pareto frontier, bytes ascending, error descending
    bool lossless_fallback = false;
    bool protected_unit = false;
    bool pinned = false;
};

bool rung_identity_less(const Rung & a, const Rung & b) {
    if (a.bytes != b.bytes) {
        return a.bytes < b.bytes;
    }
    if (a.error != b.error) {
        return a.error < b.error;
    }
    if (a.kind != b.kind) {
        return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
    }
    if (a.bits != b.bits) {
        return a.bits < b.bits;
    }
    return a.rank < b.rank;
}

bool same_rung_identity(const Rung & a, const Rung & b) {
    return a.kind == b.kind && a.bits == b.bits && a.rank == b.rank;
}

KvGeomStatus build_rungs(const UnitBase & base, const KvGeomPlannerConfig & cfg,
                         UnitRungs & out) {
    const KvGeomUnit & unit = *base.unit;
    const KvGeomUnitConstraints & c = unit.constraints;
    const KvGeomLatentSignature & sig = unit.geometry;

    out = UnitRungs{};
    out.protected_unit = base.protected_unit;
    out.pinned = c.pinned;

    std::vector<Rung> candidates;

    std::vector<uint8_t> bit_ladder = c.allowed_bits;
    if (bit_ladder.empty()) {
        for (uint32_t bits = c.min_bits; bits <= c.max_bits; ++bits) {
            bit_ladder.push_back(static_cast<uint8_t>(bits));
        }
    }
    std::sort(bit_ladder.begin(), bit_ladder.end());
    bit_ladder.erase(std::unique(bit_ladder.begin(), bit_ladder.end()), bit_ladder.end());
    for (uint8_t bits : bit_ladder) {
        if (bits < c.min_bits || bits > c.max_bits || bits == 0) {
            continue;
        }
        uint64_t bytes = 0;
        if (!bit_rung_bytes(unit, bits, bytes)) {
            return KvGeomStatus::NoDataOversized;
        }
        Rung rung;
        rung.kind = KvGeomRateKind::BitRate;
        rung.bits = bits;
        rung.bytes = bytes;
        rung.error = bit_error(bits, base.metrics);
        candidates.push_back(rung);
    }

    auto add_family = [&](bool enabled, uint32_t lo, uint32_t hi, uint32_t step,
                          uint64_t unit_bytes, KvGeomRateKind kind) -> KvGeomStatus {
        if (!enabled) {
            return KvGeomStatus::Ok;
        }
        if (step == 0 || hi < lo) {
            return KvGeomStatus::RedConstraintConflict;
        }
        const uint64_t count = (static_cast<uint64_t>(hi) - lo) / step + 1;
        if (count > cfg.max_rungs_per_unit) {
            return KvGeomStatus::NoDataOversized;
        }
        for (uint64_t value = lo; value <= hi; value += step) {
            const uint32_t rank = static_cast<uint32_t>(value);
            uint64_t bytes = 0;
            if (!rank_rung_bytes(unit, unit_bytes, rank, bytes)) {
                return KvGeomStatus::NoDataOversized;
            }
            Rung rung;
            rung.kind = kind;
            rung.rank = rank;
            rung.bytes = bytes;
            rung.error = kind == KvGeomRateKind::Rank
                             ? rank_error(rank, sig, base.metrics)
                             : tensor_error(rank, sig, base.metrics);
            candidates.push_back(rung);
            if (hi - value < step) {
                break;
            }
        }
        return KvGeomStatus::Ok;
    };

    KvGeomStatus family = add_family(c.allow_rank, c.rank_min, c.rank_max,
                                     c.rank_step, c.rank_unit_bytes,
                                     KvGeomRateKind::Rank);
    if (family != KvGeomStatus::Ok) {
        return family;
    }
    family = add_family(c.allow_tensor, c.tensor_min, c.tensor_max,
                        c.tensor_step, c.tensor_unit_bytes,
                        KvGeomRateKind::TensorRank);
    if (family != KvGeomStatus::Ok) {
        return family;
    }

    if (c.allow_lossless) {
        uint64_t bytes = 0;
        if (!raw_rung_bytes(unit, cfg.raw_bits_per_element, bytes)) {
            return KvGeomStatus::NoDataOversized;
        }
        Rung rung;
        rung.kind = KvGeomRateKind::Lossless;
        rung.bytes = bytes;
        rung.error = 0.0;
        candidates.push_back(rung);
    }

    // Byte floor/ceiling.
    std::vector<Rung> filtered;
    for (const Rung & rung : candidates) {
        if (c.min_bytes != 0 && rung.bytes < c.min_bytes) {
            continue;
        }
        if (c.max_bytes != 0 && rung.bytes > c.max_bytes) {
            continue;
        }
        filtered.push_back(rung);
    }
    candidates.swap(filtered);

    // Deduplicate identical rung identities, keeping the cheapest bytes and
    // then the lowest error.
    std::vector<Rung> unique;
    for (const Rung & rung : candidates) {
        bool merged = false;
        for (Rung & kept : unique) {
            if (same_rung_identity(kept, rung)) {
                if (rung.bytes < kept.bytes ||
                    (rung.bytes == kept.bytes && rung.error < kept.error)) {
                    kept = rung;
                }
                merged = true;
                break;
            }
        }
        if (!merged) {
            unique.push_back(rung);
        }
    }
    candidates.swap(unique);

    if (c.require_lossless) {
        std::vector<Rung> only;
        for (const Rung & rung : candidates) {
            if (rung.kind == KvGeomRateKind::Lossless) {
                only.push_back(rung);
            }
        }
        candidates.swap(only);
        if (candidates.empty()) {
            return KvGeomStatus::RedConstraintConflict;
        }
    }

    if (c.pinned) {
        std::vector<Rung> only;
        for (const Rung & rung : candidates) {
            bool match = false;
            switch (c.pinned_kind) {
            case KvGeomRateKind::BitRate:
                match = rung.kind == KvGeomRateKind::BitRate &&
                        rung.bits == c.pinned_bits;
                break;
            case KvGeomRateKind::Rank:
                match = rung.kind == KvGeomRateKind::Rank &&
                        rung.rank == c.pinned_rank;
                break;
            case KvGeomRateKind::TensorRank:
                match = rung.kind == KvGeomRateKind::TensorRank &&
                        rung.rank == c.pinned_rank;
                break;
            case KvGeomRateKind::Lossless:
                match = rung.kind == KvGeomRateKind::Lossless;
                break;
            }
            if (match) {
                only.push_back(rung);
            }
        }
        if (only.empty()) {
            return KvGeomStatus::RedConstraintConflict;
        }
        out.rungs = only;
        return KvGeomStatus::Ok;
    }

    // Attention-critical floor.
    if (out.protected_unit && (cfg.sensitive_min_bits > 0 || cfg.sensitive_min_rank > 0)) {
        std::vector<Rung> guarded;
        for (const Rung & rung : candidates) {
            bool keep = rung.kind == KvGeomRateKind::Lossless;
            if (rung.kind == KvGeomRateKind::BitRate) {
                keep = keep || rung.bits >= cfg.sensitive_min_bits;
            } else if (rung.kind == KvGeomRateKind::Rank ||
                       rung.kind == KvGeomRateKind::TensorRank) {
                keep = keep || rung.rank >= cfg.sensitive_min_rank;
            }
            if (keep) {
                guarded.push_back(rung);
            }
        }
        if (guarded.empty()) {
            return KvGeomStatus::RedConstraintConflict;
        }
        candidates.swap(guarded);
    }

    // Lossless fallback guard.
    if (cfg.lossless_guard_error > 0.0 && out.protected_unit) {
        double best_compressed = std::numeric_limits<double>::infinity();
        for (const Rung & rung : candidates) {
            if (rung.kind != KvGeomRateKind::Lossless) {
                best_compressed = std::min(best_compressed, rung.error);
            }
        }
        if (best_compressed > cfg.lossless_guard_error) {
            out.lossless_fallback = true;
            std::vector<Rung> only;
            for (const Rung & rung : candidates) {
                if (rung.kind == KvGeomRateKind::Lossless) {
                    only.push_back(rung);
                }
            }
            if (!only.empty()) {
                candidates.swap(only);
            }
        }
    }

    // Pareto frontier: ascending bytes, strictly descending error.
    std::sort(candidates.begin(), candidates.end(), rung_identity_less);
    std::vector<Rung> frontier;
    double best_error = std::numeric_limits<double>::infinity();
    for (const Rung & rung : candidates) {
        if (rung.error < best_error) {
            frontier.push_back(rung);
            best_error = rung.error;
        }
    }
    out.rungs.swap(frontier);
    if (out.rungs.empty()) {
        return KvGeomStatus::RedConstraintConflict;
    }
    return KvGeomStatus::Ok;
}

// -----------------------------------------------------------------------------
// Plan assembly
// -----------------------------------------------------------------------------

struct Selection {
    Rung rung{};
    bool pinned = false;
    bool protected_unit = false;
    bool lossless_fallback = false;
};

void seal_plan(KvGeomPlan & plan) {
    const std::string canonical = kv_geom_plan_canonical(plan);
    plan.plan_digest = kv_geom_sha256_hex(canonical);
    plan.receipt_digest = kv_geom_sha256_hex(
            "kvgeom-receipt-v1\n" + canonical + "\nplan=" + plan.plan_digest);
}

KvGeomPlan make_error_plan(KvGeomStatus status, KvGeomPlanMethod method,
                           const char * reason = nullptr) {
    KvGeomPlan plan;
    plan.status = status;
    plan.reason = reason != nullptr ? reason : kv_geom_status_reason(status);
    plan.method = method;
    seal_plan(plan);
    return plan;
}

KvGeomPlan assemble(const Prepared & prep, const std::vector<Selection> & selection,
                    KvGeomPlanMethod method, bool informative) {
    if (selection.size() != prep.units.size()) {
        return make_error_plan(KvGeomStatus::NoDataInvalid, method);
    }

    KvGeomPlan plan;
    plan.status = KvGeomStatus::Ok;
    plan.reason = kv_geom_status_reason(KvGeomStatus::Ok);
    plan.method = method;
    plan.geometry_informative = informative;
    plan.byte_budget = prep.budget;
    plan.raw_bytes = prep.raw_bytes;
    plan.total_elements = prep.total_elements;
    plan.units = static_cast<uint32_t>(prep.units.size());

    double weighted_error = 0.0;
    double total_error = 0.0;
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < prep.units.size(); ++i) {
        const UnitBase & base = prep.units[i];
        const Selection & sel = selection[i];
        if (total_bytes > std::numeric_limits<uint64_t>::max() - sel.rung.bytes) {
            return make_error_plan(KvGeomStatus::NoDataOversized, method);
        }
        total_bytes += sel.rung.bytes;

        KvGeomUnitAllocation alloc;
        alloc.id = base.unit->id;
        alloc.kind = sel.rung.kind;
        alloc.bits = sel.rung.bits;
        alloc.rank = sel.rung.rank;
        alloc.bytes = sel.rung.bytes;
        alloc.error = sel.rung.error;
        alloc.importance = base.importance;
        alloc.weight = base.weight;
        alloc.weighted_error = base.weight * sel.rung.error;
        alloc.pinned = sel.pinned;
        alloc.protected_unit = sel.protected_unit;
        alloc.lossless_fallback = sel.lossless_fallback;

        weighted_error += alloc.weighted_error;
        total_error += alloc.error;
        plan.allocations.push_back(alloc);
    }

    if (total_bytes > prep.budget) {
        return make_error_plan(KvGeomStatus::RedImpossibleBudget, method);
    }

    plan.total_bytes = total_bytes;
    plan.total_weighted_error = weighted_error;
    plan.total_error = total_error;
    plan.compression_ratio = total_bytes > 0
                                     ? static_cast<double>(prep.raw_bytes) /
                                               static_cast<double>(total_bytes)
                                     : 0.0;
    plan.retention = prep.weight_sum > 0.0
                             ? clamp01(1.0 - weighted_error / prep.weight_sum)
                             : 0.0;
    plan.mean_effective_bits =
            prep.total_elements > 0
                    ? 8.0 * static_cast<double>(total_bytes) /
                              static_cast<double>(prep.total_elements)
                    : 0.0;

    seal_plan(plan);
    return plan;
}

// -----------------------------------------------------------------------------
// Greedy fill and solvers
// -----------------------------------------------------------------------------

void fill_greedy(const Prepared & prep, const std::vector<UnitRungs> & rungs,
                 std::vector<size_t> & chosen, uint64_t & used) {
    const size_t n = rungs.size();
    for (;;) {
        double best_ratio = 0.0;
        size_t best_unit = n;
        size_t best_rung = 0;

        for (size_t i = 0; i < n; ++i) {
            const std::vector<Rung> & set = rungs[i].rungs;
            const size_t current = chosen[i];
            if (current >= set.size()) {
                continue;
            }
            const uint64_t base_bytes = used - set[current].bytes;
            const size_t j = current + 1;
            if (j >= set.size() || set[j].bytes > prep.budget - base_bytes) {
                continue;
            }
            const double delta_error = set[current].error - set[j].error;
            if (delta_error <= 0.0) {
                continue;
            }
            const double delta_bytes =
                    static_cast<double>(set[j].bytes - set[current].bytes);
            // Importance-weighted marginal gain per byte. A same-size rung
            // with lower error is a free improvement (infinite ratio).
            const double ratio = delta_bytes > 0.0
                                         ? prep.units[i].weight * delta_error / delta_bytes
                                         : std::numeric_limits<double>::infinity();

            bool better = false;
            if (best_unit == n) {
                better = true;
            } else if (ratio > best_ratio + 1e-15) {
                better = true;
            } else if (std::fabs(ratio - best_ratio) <= 1e-15 &&
                       (i < best_unit || (i == best_unit && j < best_rung))) {
                better = true;
            }
            if (better) {
                best_ratio = ratio;
                best_unit = i;
                best_rung = j;
            }
        }

        if (best_unit == n) {
            return;
        }
        used = used - rungs[best_unit].rungs[chosen[best_unit]].bytes +
               rungs[best_unit].rungs[best_rung].bytes;
        chosen[best_unit] = best_rung;
    }
}

KvGeomStatus initial_selection(const Prepared & prep,
                               const std::vector<UnitRungs> & rungs,
                               std::vector<size_t> & chosen, uint64_t & used,
                               double & error) {
    const size_t n = rungs.size();
    chosen.assign(n, 0);
    used = 0;
    error = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (rungs[i].rungs.empty()) {
            return KvGeomStatus::RedConstraintConflict;
        }
        const Rung & rung = rungs[i].rungs[0];
        if (used > std::numeric_limits<uint64_t>::max() - rung.bytes) {
            return KvGeomStatus::NoDataOversized;
        }
        used += rung.bytes;
        error += prep.units[i].weight * rung.error;
    }
    if (used > prep.budget) {
        return KvGeomStatus::RedImpossibleBudget;
    }
    return KvGeomStatus::Ok;
}

double selection_error(const Prepared & prep, const std::vector<UnitRungs> & rungs,
                       const std::vector<size_t> & chosen) {
    double error = 0.0;
    for (size_t i = 0; i < rungs.size(); ++i) {
        error += prep.units[i].weight * rungs[i].rungs[chosen[i]].error;
    }
    return error;
}

KvGeomStatus solve_greedy(const Prepared & prep,
                          const std::vector<UnitRungs> & rungs,
                          std::vector<size_t> & chosen, uint64_t & used,
                          double & error) {
    const KvGeomStatus status = initial_selection(prep, rungs, chosen, used, error);
    if (status != KvGeomStatus::Ok) {
        return status;
    }
    fill_greedy(prep, rungs, chosen, used);
    error = selection_error(prep, rungs, chosen);
    return KvGeomStatus::Ok;
}

KvGeomStatus solve_lagrangian(const Prepared & prep,
                              const std::vector<UnitRungs> & rungs,
                              std::vector<size_t> & chosen, uint64_t & used,
                              double & error) {
    // The Lagrangian relaxation is a prototype approximation: the best
    // feasible multiplier selection is repaired greedily and then compared
    // with the plain greedy result; the lower weighted error wins.
    std::vector<size_t> best;
    uint64_t best_used = 0;
    double best_error = std::numeric_limits<double>::infinity();
    const KvGeomStatus initial =
            initial_selection(prep, rungs, best, best_used, best_error);
    if (initial != KvGeomStatus::Ok) {
        return initial;
    }

    double lo = 1e-18;
    double hi = 1e6;
    for (uint32_t iter = 0; iter < 80; ++iter) {
        const double lambda = 0.5 * (lo + hi);
        std::vector<size_t> current(rungs.size(), 0);
        uint64_t current_bytes = 0;
        double current_error = 0.0;
        for (size_t i = 0; i < rungs.size(); ++i) {
            double best_objective = std::numeric_limits<double>::infinity();
            uint64_t best_bytes = std::numeric_limits<uint64_t>::max();
            size_t pick = 0;
            for (size_t j = 0; j < rungs[i].rungs.size(); ++j) {
                const Rung & rung = rungs[i].rungs[j];
                const double objective =
                        prep.units[i].weight * rung.error +
                        lambda * static_cast<double>(rung.bytes);
                if (objective < best_objective - 1e-18 ||
                    (std::fabs(objective - best_objective) <= 1e-18 &&
                     rung.bytes < best_bytes)) {
                    best_objective = objective;
                    best_bytes = rung.bytes;
                    pick = j;
                }
            }
            current[i] = pick;
            const uint64_t rung_bytes = rungs[i].rungs[pick].bytes;
            current_bytes = current_bytes >
                                            std::numeric_limits<uint64_t>::max() - rung_bytes
                                    ? std::numeric_limits<uint64_t>::max()
                                    : current_bytes + rung_bytes;
            current_error += prep.units[i].weight * rungs[i].rungs[pick].error;
        }
        if (current_bytes <= prep.budget) {
            if (current_error < best_error - 1e-15) {
                best = current;
                best_used = current_bytes;
                best_error = current_error;
            }
            lo = lambda;
        } else {
            hi = lambda;
        }
    }

    fill_greedy(prep, rungs, best, best_used);
    best_error = selection_error(prep, rungs, best);

    std::vector<size_t> greedy;
    uint64_t greedy_used = 0;
    double greedy_error = 0.0;
    if (solve_greedy(prep, rungs, greedy, greedy_used, greedy_error) != KvGeomStatus::Ok) {
        return KvGeomStatus::RedImpossibleBudget;
    }

    if (best_error < greedy_error - 1e-15 ||
        (std::fabs(best_error - greedy_error) <= 1e-15 && best_used < greedy_used)) {
        chosen = best;
        used = best_used;
        error = best_error;
    } else {
        chosen = greedy;
        used = greedy_used;
        error = greedy_error;
    }
    return KvGeomStatus::Ok;
}

KvGeomStatus solve_waterfilling(const Prepared & prep,
                                const std::vector<UnitRungs> & rungs,
                                std::vector<size_t> & chosen, uint64_t & used,
                                double & error) {
    const KvGeomStatus status = initial_selection(prep, rungs, chosen, used, error);
    if (status != KvGeomStatus::Ok) {
        return status;
    }
    const uint64_t remaining = prep.budget - used;
    const double weight_sum = prep.weight_sum;
    for (size_t i = 0; i < rungs.size(); ++i) {
        const double share = weight_sum > 0.0
                                     ? static_cast<double>(remaining) *
                                               prep.units[i].weight / weight_sum
                                     : static_cast<double>(remaining) /
                                               static_cast<double>(rungs.size());
        const double target = static_cast<double>(rungs[i].rungs[0].bytes) + share;
        size_t pick = 0;
        for (size_t j = 1; j < rungs[i].rungs.size(); ++j) {
            if (static_cast<double>(rungs[i].rungs[j].bytes) <= target) {
                pick = j;
            } else {
                break;
            }
        }
        used = used - rungs[i].rungs[chosen[i]].bytes + rungs[i].rungs[pick].bytes;
        chosen[i] = pick;
    }

    // Floating-point shares can round a few bytes over the budget. Downgrade
    // the lowest-weight units until feasible.
    while (used > prep.budget) {
        size_t pick = rungs.size();
        for (size_t i = 0; i < rungs.size(); ++i) {
            if (chosen[i] == 0) {
                continue;
            }
            if (pick == rungs.size() ||
                prep.units[i].weight < prep.units[pick].weight ||
                (prep.units[i].weight == prep.units[pick].weight && i > pick)) {
                pick = i;
            }
        }
        if (pick == rungs.size()) {
            return KvGeomStatus::RedImpossibleBudget;
        }
        const uint64_t before = rungs[pick].rungs[chosen[pick]].bytes;
        chosen[pick] -= 1;
        used -= before - rungs[pick].rungs[chosen[pick]].bytes;
    }

    fill_greedy(prep, rungs, chosen, used);
    error = selection_error(prep, rungs, chosen);
    return KvGeomStatus::Ok;
}

KvGeomStatus solve(const Prepared & prep, const KvGeomPlannerConfig & cfg,
                   const std::vector<UnitRungs> & rungs,
                   std::vector<size_t> & chosen, uint64_t & used, double & error) {
    switch (cfg.method) {
    case KvGeomPlanMethod::Greedy:
    case KvGeomPlanMethod::GeometryBlind:
        return solve_greedy(prep, rungs, chosen, used, error);
    case KvGeomPlanMethod::Lagrangian:
        return solve_lagrangian(prep, rungs, chosen, used, error);
    case KvGeomPlanMethod::WaterFilling:
        return solve_waterfilling(prep, rungs, chosen, used, error);
    case KvGeomPlanMethod::Uniform:
    case KvGeomPlanMethod::Static:
        break;
    }
    return KvGeomStatus::NoDataInvalid;
}

KvGeomPlan solve_geometry(const std::vector<KvGeomUnit> & units,
                          const KvGeomPlannerConfig & cfg, bool blind) {
    const KvGeomPlanMethod method =
            blind ? KvGeomPlanMethod::GeometryBlind : cfg.method;
    Prepared prep = prepare(units, cfg, blind);
    if (prep.status != KvGeomStatus::Ok) {
        return make_error_plan(prep.status, method, prep.reason);
    }
    if (!blind && prep.units.size() > 1 && !prep.informative) {
        // Isotropic geometry across several units: reduce exactly to the
        // uniform control instead of claiming a geometry win. A single unit
        // has no differential signal either, but still runs the solver so its
        // pinned/protected/lossless guards apply.
        return kv_geom_plan_uniform(units, cfg);
    }

    std::vector<UnitRungs> rungs(prep.units.size());
    for (size_t i = 0; i < prep.units.size(); ++i) {
        const KvGeomStatus status = build_rungs(prep.units[i], cfg, rungs[i]);
        if (status != KvGeomStatus::Ok) {
            return make_error_plan(status, method);
        }
    }

    std::vector<size_t> chosen;
    uint64_t used = 0;
    double error = 0.0;
    const KvGeomStatus status = solve(prep, cfg, rungs, chosen, used, error);
    if (status != KvGeomStatus::Ok) {
        return make_error_plan(status, method);
    }

    std::vector<Selection> selection(prep.units.size());
    for (size_t i = 0; i < prep.units.size(); ++i) {
        selection[i].rung = rungs[i].rungs[chosen[i]];
        selection[i].pinned = rungs[i].pinned;
        selection[i].protected_unit = rungs[i].protected_unit;
        selection[i].lossless_fallback = rungs[i].lossless_fallback;
    }
    return assemble(prep, selection, method, !blind && prep.informative);
}

// Fixed rung bytes for a pinned unit (used by the uniform/static controls).
KvGeomStatus pinned_selection(const UnitBase & base, const KvGeomPlannerConfig & cfg,
                              Selection & out) {
    const KvGeomUnit & unit = *base.unit;
    const KvGeomUnitConstraints & c = unit.constraints;
    Rung rung;
    rung.kind = c.pinned_kind;
    uint64_t bytes = 0;
    switch (c.pinned_kind) {
    case KvGeomRateKind::BitRate:
        if (!bit_rung_bytes(unit, c.pinned_bits, bytes)) {
            return KvGeomStatus::NoDataOversized;
        }
        rung.bits = c.pinned_bits;
        rung.error = bit_error(c.pinned_bits, base.metrics);
        break;
    case KvGeomRateKind::Rank:
        if (!rank_rung_bytes(unit, c.rank_unit_bytes, c.pinned_rank, bytes)) {
            return KvGeomStatus::NoDataOversized;
        }
        rung.rank = c.pinned_rank;
        rung.error = rank_error(c.pinned_rank, unit.geometry, base.metrics);
        break;
    case KvGeomRateKind::TensorRank:
        if (!rank_rung_bytes(unit, c.tensor_unit_bytes, c.pinned_rank, bytes)) {
            return KvGeomStatus::NoDataOversized;
        }
        rung.rank = c.pinned_rank;
        rung.error = tensor_error(c.pinned_rank, unit.geometry, base.metrics);
        break;
    case KvGeomRateKind::Lossless:
        if (!raw_rung_bytes(unit, cfg.raw_bits_per_element, bytes)) {
            return KvGeomStatus::NoDataOversized;
        }
        rung.error = 0.0;
        break;
    }
    if ((c.min_bytes != 0 && bytes < c.min_bytes) ||
        (c.max_bytes != 0 && bytes > c.max_bytes)) {
        return KvGeomStatus::RedConstraintConflict;
    }
    rung.bytes = bytes;
    out.rung = rung;
    out.pinned = true;
    out.protected_unit = base.protected_unit;
    return KvGeomStatus::Ok;
}

std::vector<uint8_t> allowed_bits_for(const UnitBase & base,
                                     const KvGeomPlannerConfig & cfg) {
    const KvGeomUnit & unit = *base.unit;
    const KvGeomUnitConstraints & c = unit.constraints;
    std::vector<uint8_t> ladder = c.allowed_bits;
    if (ladder.empty()) {
        for (uint32_t bits = c.min_bits; bits <= c.max_bits; ++bits) {
            ladder.push_back(static_cast<uint8_t>(bits));
        }
    }
    std::sort(ladder.begin(), ladder.end());
    ladder.erase(std::unique(ladder.begin(), ladder.end()), ladder.end());

    std::vector<uint8_t> out;
    for (uint8_t bits : ladder) {
        if (bits < c.min_bits || bits > c.max_bits || bits == 0) {
            continue;
        }
        if (base.protected_unit && bits < cfg.sensitive_min_bits) {
            continue;
        }
        out.push_back(bits);
    }
    return out;
}

KvGeomPlan solve_uniform(const std::vector<KvGeomUnit> & units,
                         const KvGeomPlannerConfig & cfg) {
    const KvGeomPlanMethod method = KvGeomPlanMethod::Uniform;
    Prepared prep = prepare(units, cfg, false);
    if (prep.status != KvGeomStatus::Ok) {
        return make_error_plan(prep.status, method, prep.reason);
    }

    std::vector<Selection> selection(prep.units.size());
    uint64_t fixed_bytes = 0;
    for (size_t i = 0; i < prep.units.size(); ++i) {
        if (!prep.units[i].unit->constraints.pinned) {
            continue;
        }
        const KvGeomStatus status = pinned_selection(prep.units[i], cfg, selection[i]);
        if (status != KvGeomStatus::Ok) {
            return make_error_plan(status, method);
        }
        if (fixed_bytes > std::numeric_limits<uint64_t>::max() - selection[i].rung.bytes) {
            return make_error_plan(KvGeomStatus::NoDataOversized, method);
        }
        fixed_bytes += selection[i].rung.bytes;
    }
    if (fixed_bytes > prep.budget) {
        return make_error_plan(KvGeomStatus::RedImpossibleBudget, method);
    }

    std::vector<uint8_t> common;
    bool first = true;
    for (const UnitBase & base : prep.units) {
        if (base.unit->constraints.pinned) {
            continue;
        }
        const std::vector<uint8_t> ladder = allowed_bits_for(base, cfg);
        if (ladder.empty()) {
            return make_error_plan(KvGeomStatus::NoDataNoCommonRate, method);
        }
        if (first) {
            common = ladder;
            first = false;
        } else {
            std::vector<uint8_t> intersection;
            std::set_intersection(common.begin(), common.end(), ladder.begin(),
                                  ladder.end(), std::back_inserter(intersection));
            common.swap(intersection);
        }
        if (common.empty()) {
            return make_error_plan(KvGeomStatus::NoDataNoCommonRate, method);
        }
    }

    bool found = false;
    uint8_t best_bits = 0;
    uint64_t best_total = 0;
    if (first) {
        // Every unit is pinned.
        found = true;
        best_total = fixed_bytes;
    } else {
        for (uint8_t bits : common) {
            uint64_t total = fixed_bytes;
            bool overflow = false;
            for (size_t i = 0; i < prep.units.size(); ++i) {
                if (prep.units[i].unit->constraints.pinned) {
                    continue;
                }
                uint64_t bytes = 0;
                if (!bit_rung_bytes(*prep.units[i].unit, bits, bytes)) {
                    return make_error_plan(KvGeomStatus::NoDataOversized, method);
                }
                if (total > std::numeric_limits<uint64_t>::max() - bytes) {
                    overflow = true;
                    break;
                }
                total += bytes;
            }
            if (overflow) {
                return make_error_plan(KvGeomStatus::NoDataOversized, method);
            }
            if (total <= prep.budget) {
                found = true;
                best_bits = bits;
                best_total = total;
            } else {
                break;
            }
        }
    }
    if (!found) {
        return make_error_plan(KvGeomStatus::RedImpossibleBudget, method);
    }

    for (size_t i = 0; i < prep.units.size(); ++i) {
        if (prep.units[i].unit->constraints.pinned) {
            continue;
        }
        Selection sel;
        sel.rung.kind = KvGeomRateKind::BitRate;
        sel.rung.bits = best_bits;
        if (!bit_rung_bytes(*prep.units[i].unit, best_bits, sel.rung.bytes)) {
            return make_error_plan(KvGeomStatus::NoDataOversized, method);
        }
        sel.rung.error = bit_error(best_bits, prep.units[i].metrics);
        sel.protected_unit = prep.units[i].protected_unit;
        selection[i] = sel;
    }

    KvGeomPlan plan = assemble(prep, selection, method, false);
    if (plan.status == KvGeomStatus::Ok && plan.total_bytes != best_total) {
        return make_error_plan(KvGeomStatus::NoDataInvalid, method);
    }
    return plan;
}

KvGeomPlan solve_static(const std::vector<KvGeomUnit> & units,
                        const KvGeomPlannerConfig & cfg) {
    const KvGeomPlanMethod method = KvGeomPlanMethod::Static;
    Prepared prep = prepare(units, cfg, false);
    if (prep.status != KvGeomStatus::Ok) {
        return make_error_plan(prep.status, method, prep.reason);
    }

    std::vector<Selection> selection(prep.units.size());
    std::vector<std::vector<uint8_t>> ladders(prep.units.size());
    std::vector<size_t> position(prep.units.size(), 0);
    for (size_t i = 0; i < prep.units.size(); ++i) {
        const UnitBase & base = prep.units[i];
        if (base.unit->constraints.pinned) {
            const KvGeomStatus status = pinned_selection(base, cfg, selection[i]);
            if (status != KvGeomStatus::Ok) {
                return make_error_plan(status, method);
            }
            continue;
        }
        ladders[i] = allowed_bits_for(base, cfg);
        if (ladders[i].empty()) {
            return make_error_plan(KvGeomStatus::NoDataNoCommonRate, method);
        }
        size_t pick = 0;
        for (size_t j = 0; j < ladders[i].size(); ++j) {
            if (ladders[i][j] <= cfg.static_bits) {
                pick = j;
            }
        }
        position[i] = pick;
        Selection sel;
        sel.rung.kind = KvGeomRateKind::BitRate;
        sel.rung.bits = ladders[i][pick];
        if (!bit_rung_bytes(*base.unit, sel.rung.bits, sel.rung.bytes)) {
            return make_error_plan(KvGeomStatus::NoDataOversized, method);
        }
        sel.rung.error = bit_error(sel.rung.bits, base.metrics);
        sel.protected_unit = base.protected_unit;
        selection[i] = sel;
    }

    uint64_t used = 0;
    for (const Selection & sel : selection) {
        if (used > std::numeric_limits<uint64_t>::max() - sel.rung.bytes) {
            return make_error_plan(KvGeomStatus::NoDataOversized, method);
        }
        used += sel.rung.bytes;
    }

    while (used > prep.budget) {
        size_t pick = prep.units.size();
        for (size_t i = 0; i < prep.units.size(); ++i) {
            if (prep.units[i].unit->constraints.pinned) {
                continue;
            }
            if (position[i] == 0) {
                continue;
            }
            if (pick == prep.units.size() ||
                prep.units[i].true_importance < prep.units[pick].true_importance ||
                (prep.units[i].true_importance == prep.units[pick].true_importance &&
                 i > pick)) {
                pick = i;
            }
        }
        if (pick == prep.units.size()) {
            return make_error_plan(KvGeomStatus::RedImpossibleBudget, method);
        }
        position[pick] -= 1;
        const uint8_t next_bits = ladders[pick][position[pick]];
        uint64_t next_bytes = 0;
        if (!bit_rung_bytes(*prep.units[pick].unit, next_bits, next_bytes)) {
            return make_error_plan(KvGeomStatus::NoDataOversized, method);
        }
        used = used - selection[pick].rung.bytes + next_bytes;
        selection[pick].rung.bits = next_bits;
        selection[pick].rung.bytes = next_bytes;
        selection[pick].rung.error = bit_error(next_bits, prep.units[pick].metrics);
    }

    return assemble(prep, selection, method, false);
}

} // namespace

// -----------------------------------------------------------------------------
// SHA-256 public surface
// -----------------------------------------------------------------------------

void kv_geom_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    size_t offset = 0;
    while (len - offset >= 64) {
        sha256_compress(state, data + offset);
        offset += 64;
    }

    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t remaining = len - offset;
    if (remaining > 0) {
        std::memcpy(tail, data + offset, remaining);
    }
    tail[remaining] = 0x80;
    const size_t padded = remaining + 1 + 8 <= 64 ? 64 : 128;
    const uint64_t bit_length = static_cast<uint64_t>(len) * 8u;
    for (uint32_t i = 0; i < 8; ++i) {
        tail[padded - 1 - i] = static_cast<uint8_t>((bit_length >> (8u * i)) & 0xffu);
    }
    sha256_compress(state, tail);
    if (padded == 128) {
        sha256_compress(state, tail + 64);
    }

    for (uint32_t i = 0; i < 8; ++i) {
        out[4u * i + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xffu);
        out[4u * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xffu);
        out[4u * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xffu);
        out[4u * i + 3] = static_cast<uint8_t>(state[i] & 0xffu);
    }
}

std::string kv_geom_hex_digest(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint32_t i = 0; i < 32; ++i) {
        out.push_back(kHex[digest[i] >> 4]);
        out.push_back(kHex[digest[i] & 0x0fu]);
    }
    return out;
}

std::string kv_geom_sha256_hex(const std::string & bytes) {
    uint8_t digest[32];
    kv_geom_sha256(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), digest);
    return kv_geom_hex_digest(digest);
}

// -----------------------------------------------------------------------------
// Identity
// -----------------------------------------------------------------------------

const char * kv_geom_stream_name(KvGeomStream stream) noexcept {
    switch (stream) {
    case KvGeomStream::Key:
        return "K";
    case KvGeomStream::Value:
        return "V";
    }
    return "?";
}

bool operator==(const KvGeomUnitId & a, const KvGeomUnitId & b) noexcept {
    return a.layer == b.layer && a.head == b.head && a.stream == b.stream;
}

bool operator!=(const KvGeomUnitId & a, const KvGeomUnitId & b) noexcept {
    return !(a == b);
}

std::string kv_geom_unit_id_string(const KvGeomUnitId & id) {
    return "L" + std::to_string(id.layer) + ".H" + std::to_string(id.head) + "." +
           kv_geom_stream_name(id.stream);
}

// -----------------------------------------------------------------------------
// Signature, metrics and importance
// -----------------------------------------------------------------------------

bool kv_geom_signature_valid(const KvGeomLatentSignature & sig,
                             const char ** reason) noexcept {
    auto fail = [&](const char * tag) {
        if (reason != nullptr) {
            *reason = tag;
        }
        return false;
    };

    if (sig.covariance_eigenvalues.size() > 65536u) {
        return fail("NODATA:invalid-input");
    }
    for (size_t i = 0; i < sig.covariance_eigenvalues.size(); ++i) {
        const double value = sig.covariance_eigenvalues[i];
        if (!finite(value)) {
            return fail("NODATA:non-finite");
        }
        if (value < 0.0) {
            return fail("NODATA:invalid-input");
        }
        if (i > 0 && value > sig.covariance_eigenvalues[i - 1]) {
            return fail("NODATA:invalid-input");
        }
    }
    if (!sig.covariance_eigenvalues.empty() &&
        !(covariance_energy(sig.covariance_eigenvalues) > 0.0)) {
        return fail("NODATA:invalid-input");
    }

    const double declared[3] = {sig.effective_rank, sig.participation_ratio,
                                sig.spectral_energy};
    for (double value : declared) {
        if (!finite(value)) {
            return fail("NODATA:non-finite");
        }
        if (value < 0.0) {
            return fail("NODATA:invalid-input");
        }
    }
    if (!finite(sig.holonomy) || !finite(sig.attention_sensitivity)) {
        return fail("NODATA:non-finite");
    }
    if (sig.holonomy < 0.0 || sig.attention_sensitivity < 0.0) {
        return fail("NODATA:invalid-input");
    }
    for (double angle : sig.principal_angles) {
        if (!finite(angle)) {
            return fail("NODATA:non-finite");
        }
        if (angle < 0.0 || angle > kPi / 2.0 + 1e-9) {
            return fail("NODATA:invalid-input");
        }
    }
    if (sig.covariance_eigenvalues.empty() && !(sig.effective_rank > 0.0)) {
        return fail("NODATA:missing-geometry");
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return true;
}

bool kv_geom_derive_metrics(const KvGeomLatentSignature & sig,
                           KvGeomDerivedMetrics & out,
                           const char ** reason) noexcept {
    KvGeomDerivedMetrics metrics;
    if (!kv_geom_signature_valid(sig, reason)) {
        out = metrics;
        return false;
    }

    if (!sig.covariance_eigenvalues.empty()) {
        metrics.has_covariance = true;
        metrics.ambient_dim = static_cast<uint32_t>(sig.covariance_eigenvalues.size());
        double energy = 0.0;
        double energy_sq = 0.0;
        for (double value : sig.covariance_eigenvalues) {
            energy += value;
            energy_sq += value * value;
        }
        metrics.spectral_energy = energy;
        metrics.max_eigenvalue = sig.covariance_eigenvalues.front();
        metrics.stable_rank = metrics.max_eigenvalue > 0.0
                                      ? energy / metrics.max_eigenvalue
                                      : 0.0;
        metrics.participation_ratio = energy_sq > 0.0 ? energy * energy / energy_sq : 0.0;
        double entropy = 0.0;
        for (double value : sig.covariance_eigenvalues) {
            const double p = value / energy;
            if (p > 0.0) {
                entropy -= p * std::log(p);
            }
        }
        metrics.effective_rank = std::exp(entropy);
    } else {
        metrics.ambient_dim = static_cast<uint32_t>(
                std::max(1.0, std::ceil(std::max({1.0, sig.effective_rank,
                                                  sig.participation_ratio}))));
        metrics.effective_rank = sig.effective_rank;
        metrics.participation_ratio =
                sig.participation_ratio > 0.0 ? sig.participation_ratio
                                             : sig.effective_rank;
        metrics.spectral_energy =
                sig.spectral_energy > 0.0 ? sig.spectral_energy : sig.effective_rank;
        metrics.max_eigenvalue = metrics.effective_rank > 0.0
                                         ? metrics.spectral_energy /
                                                   metrics.effective_rank
                                         : 0.0;
        metrics.stable_rank = metrics.effective_rank;
    }

    if (metrics.ambient_dim > 1) {
        metrics.anisotropy =
                clamp01(1.0 - metrics.participation_ratio /
                                      static_cast<double>(metrics.ambient_dim));
    }

    if (sig.principal_angles.empty()) {
        metrics.principal_overlap = 1.0;
    } else {
        double overlap = 0.0;
        double angle_sum = 0.0;
        double angle_sq = 0.0;
        for (double angle : sig.principal_angles) {
            const double bounded = std::min(angle, kPi / 2.0);
            const double cosine = std::cos(bounded);
            overlap += cosine * cosine;
            angle_sum += bounded;
            angle_sq += bounded * bounded;
        }
        const double count = static_cast<double>(sig.principal_angles.size());
        metrics.principal_overlap = clamp01(overlap / count);
        metrics.mean_principal_angle = angle_sum / count;
        metrics.grassmann_distance = std::sqrt(angle_sq);
    }

    metrics.holonomy_normalized = std::min(sig.holonomy / kPi, 1.0);
    metrics.sensitivity_normalized =
            sig.attention_sensitivity / (1.0 + sig.attention_sensitivity);

    out = metrics;
    if (reason != nullptr) {
        *reason = "OK";
    }
    return true;
}

double kv_geom_importance(const KvGeomDerivedMetrics & metrics,
                          const KvGeomImportanceWeights & weights) noexcept {
    const double weight_sum = weights.effective_dimension + weights.participation +
                              weights.subspace + weights.holonomy + weights.attention;
    if (!(weight_sum > 0.0)) {
        return 0.0;
    }
    const double ambient = std::max(1.0, static_cast<double>(metrics.ambient_dim));
    const double effective_ratio = clamp01(metrics.effective_rank / ambient);
    const double participation_ratio = clamp01(metrics.participation_ratio / ambient);
    const double subspace = clamp01(1.0 - metrics.principal_overlap);
    const double score = weights.effective_dimension * effective_ratio +
                         weights.participation * participation_ratio +
                         weights.subspace * subspace +
                         weights.holonomy * metrics.holonomy_normalized +
                         weights.attention * metrics.sensitivity_normalized;
    return clamp01(score / weight_sum);
}

// -----------------------------------------------------------------------------
// Names, config and status
// -----------------------------------------------------------------------------

const char * kv_geom_rate_kind_name(KvGeomRateKind kind) noexcept {
    switch (kind) {
    case KvGeomRateKind::BitRate:
        return "bit-rate";
    case KvGeomRateKind::Rank:
        return "rank";
    case KvGeomRateKind::TensorRank:
        return "tensor-rank";
    case KvGeomRateKind::Lossless:
        return "lossless";
    }
    return "?";
}

const char * kv_geom_plan_method_name(KvGeomPlanMethod method) noexcept {
    switch (method) {
    case KvGeomPlanMethod::Greedy:
        return "greedy";
    case KvGeomPlanMethod::Lagrangian:
        return "lagrangian";
    case KvGeomPlanMethod::WaterFilling:
        return "water-filling";
    case KvGeomPlanMethod::Uniform:
        return "uniform";
    case KvGeomPlanMethod::Static:
        return "static";
    case KvGeomPlanMethod::GeometryBlind:
        return "geometry-blind-greedy";
    }
    return "?";
}

bool kv_geom_config_valid(const KvGeomPlannerConfig & cfg,
                          const char ** reason) noexcept {
    auto fail = [&](const char * tag) {
        if (reason != nullptr) {
            *reason = tag;
        }
        return false;
    };
    if (cfg.total_byte_budget == 0 && !(cfg.target_compression_ratio > 0.0)) {
        return fail("NODATA:invalid-input");
    }
    if (!finite(cfg.target_compression_ratio) || cfg.target_compression_ratio < 0.0) {
        return fail("NODATA:invalid-input");
    }
    if (cfg.target_compression_ratio > 0.0 && cfg.target_compression_ratio < 1.0) {
        return fail("RED:constraint-conflict");
    }
    if (cfg.raw_bits_per_element == 0 || cfg.raw_bits_per_element > 64) {
        return fail("NODATA:invalid-input");
    }

    const double weights[5] = {
        cfg.weights.effective_dimension, cfg.weights.participation,
        cfg.weights.subspace, cfg.weights.holonomy, cfg.weights.attention,
    };
    double weight_sum = 0.0;
    for (double value : weights) {
        if (!finite(value) || value < 0.0) {
            return fail("NODATA:invalid-input");
        }
        weight_sum += value;
    }
    if (!(weight_sum > 0.0)) {
        return fail("NODATA:invalid-input");
    }
    if (!finite(cfg.base_weight) || cfg.base_weight < 0.0 ||
        !finite(cfg.importance_gain) || cfg.importance_gain < 0.0 ||
        !(cfg.base_weight + cfg.importance_gain > 0.0)) {
        return fail("NODATA:invalid-input");
    }
    if (!finite(cfg.sensitive_threshold) || cfg.sensitive_threshold < 0.0 ||
        cfg.sensitive_threshold > 1.0) {
        return fail("NODATA:invalid-input");
    }
    if (cfg.static_bits == 0 || cfg.static_bits > 64) {
        return fail("NODATA:invalid-input");
    }
    if (!finite(cfg.lossless_guard_error) || cfg.lossless_guard_error < 0.0 ||
        !finite(cfg.isotropic_spread_threshold) ||
        cfg.isotropic_spread_threshold < 0.0 ||
        !finite(cfg.compare_tolerance) || cfg.compare_tolerance < 0.0) {
        return fail("NODATA:invalid-input");
    }
    if (cfg.max_units == 0 || cfg.max_rungs_per_unit == 0) {
        return fail("NODATA:invalid-input");
    }
    if (reason != nullptr) {
        *reason = "OK";
    }
    return true;
}

const char * kv_geom_status_reason(KvGeomStatus status) noexcept {
    switch (status) {
    case KvGeomStatus::Ok:
        return "OK";
    case KvGeomStatus::RedImpossibleBudget:
        return "RED:impossible-budget";
    case KvGeomStatus::RedConstraintConflict:
        return "RED:constraint-conflict";
    case KvGeomStatus::NoDataMissing:
        return "NODATA:missing-unit";
    case KvGeomStatus::NoDataNonFinite:
        return "NODATA:non-finite";
    case KvGeomStatus::NoDataInvalid:
        return "NODATA:invalid-input";
    case KvGeomStatus::NoDataTampered:
        return "NODATA:tampered-receipt";
    case KvGeomStatus::NoDataEmpty:
        return "NODATA:empty-units";
    case KvGeomStatus::NoDataNoCommonRate:
        return "NODATA:no-common-rate";
    case KvGeomStatus::NoDataOversized:
        return "NODATA:oversized";
    }
    return "NODATA:unknown";
}

const char * kv_geom_execution_class() noexcept {
    return "classical-cpu-deterministic-synthetic-no-spacetime-claim";
}

// -----------------------------------------------------------------------------
// Canonical plan and receipt
// -----------------------------------------------------------------------------

std::string kv_geom_plan_canonical(const KvGeomPlan & plan) {
    std::string out;
    out += "kvgeom-plan-v1\n";
    out += "status=";
    out += plan.reason != nullptr ? plan.reason : "NODATA:invalid-input";
    out += "\nmethod=";
    out += kv_geom_plan_method_name(plan.method);
    out += "\ninformative=";
    out += plan.geometry_informative ? "1" : "0";
    out += "\nbyte_budget=" + format_u64(plan.byte_budget);
    out += "\nraw_bytes=" + format_u64(plan.raw_bytes);
    out += "\ntotal_bytes=" + format_u64(plan.total_bytes);
    out += "\ntotal_elements=" + format_u64(plan.total_elements);
    out += "\nunits=" + format_u64(plan.units);
    out += "\ncompression_ratio=" + format_double(plan.compression_ratio);
    out += "\ntotal_error=" + format_double(plan.total_error);
    out += "\ntotal_weighted_error=" + format_double(plan.total_weighted_error);
    out += "\nretention=" + format_double(plan.retention);
    out += "\nmean_effective_bits=" + format_double(plan.mean_effective_bits);
    out += "\nexecution_class=";
    out += plan.execution_class != nullptr ? plan.execution_class
                                           : kv_geom_execution_class();
    out += "\n";
    for (const KvGeomUnitAllocation & alloc : plan.allocations) {
        out += "alloc=";
        out += kv_geom_unit_id_string(alloc.id);
        out += "|kind=";
        out += kv_geom_rate_kind_name(alloc.kind);
        out += "|bits=" + format_u64(alloc.bits);
        out += "|rank=" + format_u64(alloc.rank);
        out += "|bytes=" + format_u64(alloc.bytes);
        out += "|error=" + format_double(alloc.error);
        out += "|importance=" + format_double(alloc.importance);
        out += "|weight=" + format_double(alloc.weight);
        out += "|weighted=" + format_double(alloc.weighted_error);
        out += "|pinned=";
        out += alloc.pinned ? "1" : "0";
        out += "|protected=";
        out += alloc.protected_unit ? "1" : "0";
        out += "|lossless=";
        out += alloc.lossless_fallback ? "1" : "0";
        out += "\n";
    }
    return out;
}

bool kv_geom_verify_receipt(const KvGeomPlan & plan) {
    const std::string canonical = kv_geom_plan_canonical(plan);
    const std::string plan_digest = kv_geom_sha256_hex(canonical);
    const std::string receipt_digest = kv_geom_sha256_hex(
            "kvgeom-receipt-v1\n" + canonical + "\nplan=" + plan_digest);
    return plan_digest == plan.plan_digest && receipt_digest == plan.receipt_digest;
}

KvGeomStatus kv_geom_integrity_status(const KvGeomPlan & plan) {
    return kv_geom_verify_receipt(plan) ? KvGeomStatus::Ok
                                       : KvGeomStatus::NoDataTampered;
}

// -----------------------------------------------------------------------------
// Public planners
// -----------------------------------------------------------------------------

KvGeomPlan kv_geom_plan(const std::vector<KvGeomUnit> & units,
                        const KvGeomPlannerConfig & cfg) {
    switch (cfg.method) {
    case KvGeomPlanMethod::Uniform:
        return kv_geom_plan_uniform(units, cfg);
    case KvGeomPlanMethod::Static:
        return kv_geom_plan_static(units, cfg);
    case KvGeomPlanMethod::GeometryBlind:
        return kv_geom_plan_geometry_blind(units, cfg);
    case KvGeomPlanMethod::Greedy:
    case KvGeomPlanMethod::Lagrangian:
    case KvGeomPlanMethod::WaterFilling:
        break;
    }
    return solve_geometry(units, cfg, false);
}

KvGeomPlan kv_geom_plan_uniform(const std::vector<KvGeomUnit> & units,
                                const KvGeomPlannerConfig & cfg) {
    return solve_uniform(units, cfg);
}

KvGeomPlan kv_geom_plan_static(const std::vector<KvGeomUnit> & units,
                               const KvGeomPlannerConfig & cfg) {
    return solve_static(units, cfg);
}

KvGeomPlan kv_geom_plan_geometry_blind(const std::vector<KvGeomUnit> & units,
                                       const KvGeomPlannerConfig & cfg) {
    return solve_geometry(units, cfg, true);
}

// -----------------------------------------------------------------------------
// Comparison
// -----------------------------------------------------------------------------

KvGeomComparison kv_geom_compare(const KvGeomPlan & geometry,
                                 const KvGeomPlan & uniform,
                                 const KvGeomPlan & static_control,
                                 const KvGeomPlan & blind,
                                 double tolerance) {
    KvGeomComparison out;
    if (!finite(tolerance) || tolerance < 0.0) {
        out.reason = "NODATA:invalid-tolerance";
        return out;
    }
    if (geometry.status != KvGeomStatus::Ok || uniform.status != KvGeomStatus::Ok ||
        static_control.status != KvGeomStatus::Ok || blind.status != KvGeomStatus::Ok) {
        out.comparable = false;
        out.reason = "NODATA:control-failed";
        return out;
    }

    out.comparable = true;
    out.reason = "OK";
    out.error_geometry = geometry.total_weighted_error;
    out.error_uniform = uniform.total_weighted_error;
    out.error_static = static_control.total_weighted_error;
    out.error_blind = blind.total_weighted_error;

    // Re-score every plan under the geometry plan's per-unit weights. This is
    // the common objective; a control's own weights are not comparable.
    auto common_score = [&](const KvGeomPlan & plan) {
        double score = 0.0;
        for (const KvGeomUnitAllocation & alloc : plan.allocations) {
            bool found = false;
            double weight = 0.0;
            for (const KvGeomUnitAllocation & ref : geometry.allocations) {
                if (ref.id == alloc.id) {
                    weight = ref.weight;
                    found = true;
                    break;
                }
            }
            if (!found) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            score += weight * alloc.error;
        }
        return score;
    };

    out.score_geometry = common_score(geometry);
    out.score_uniform = common_score(uniform);
    out.score_static = common_score(static_control);
    out.score_blind = common_score(blind);
    if (!finite(out.score_geometry) || !finite(out.score_uniform) ||
        !finite(out.score_static) || !finite(out.score_blind)) {
        out.comparable = false;
        out.reason = "NODATA:not-comparable";
        return out;
    }

    out.ratio_vs_uniform = safe_ratio(out.score_geometry, out.score_uniform);
    out.ratio_vs_static = safe_ratio(out.score_geometry, out.score_static);
    out.ratio_vs_blind = safe_ratio(out.score_geometry, out.score_blind);

    out.bytes_geometry = geometry.total_bytes;
    out.bytes_uniform = uniform.total_bytes;
    out.bytes_static = static_control.total_bytes;
    out.bytes_blind = blind.total_bytes;

    const bool informative = geometry.geometry_informative;
    auto beats = [&](double control_score, uint64_t control_bytes) {
        return informative && geometry.total_bytes <= control_bytes &&
               out.score_geometry < control_score - tolerance;
    };
    out.geometry_beats_uniform = beats(out.score_uniform, out.bytes_uniform);
    out.geometry_beats_static = beats(out.score_static, out.bytes_static);
    out.geometry_beats_blind = beats(out.score_blind, out.bytes_blind);

    out.geometry_equal_uniform =
            error_close(out.score_geometry, out.score_uniform, tolerance);
    out.geometry_equal_static =
            error_close(out.score_geometry, out.score_static, tolerance);
    out.geometry_equal_blind =
            error_close(out.score_geometry, out.score_blind, tolerance);
    return out;
}

KvGeomControlSuite kv_geom_plan_with_controls(
        const std::vector<KvGeomUnit> & units,
        const KvGeomPlannerConfig & cfg) {
    KvGeomControlSuite suite;
    suite.geometry = kv_geom_plan(units, cfg);
    suite.uniform = kv_geom_plan_uniform(units, cfg);
    suite.static_control = kv_geom_plan_static(units, cfg);
    suite.blind = kv_geom_plan_geometry_blind(units, cfg);
    suite.comparison = kv_geom_compare(suite.geometry, suite.uniform,
                                      suite.static_control, suite.blind,
                                      cfg.compare_tolerance);
    return suite;
}

} // namespace kvgeom
} // namespace cyber_llama
