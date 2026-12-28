// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_joint_policy; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Deterministic joint KV compression / eviction / recomputation policy
// prototype (R218).
//
// Classical CPU only: this file implements a bounded Pareto dynamic program, a
// greedy marginal-cost climb and a Lagrangian price search over synthetic
// error/cost curves. It makes no claim about real model quality and no quantum
// algorithm, quantum speedup or hardware claim.
//
// Dependencies: C++17 standard library only.

#include "cyber_llama/kv_joint_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace kvjoint {

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

const char * kv_joint_code_name(KvJointCode code) noexcept {
    switch (code) {
        case KvJointCode::Ok:               return "ok";
        case KvJointCode::InvalidConfig:    return "invalid-config";
        case KvJointCode::InvalidArgument:  return "invalid-argument";
        case KvJointCode::MissingInput:     return "missing-input";
        case KvJointCode::MissingSegment:   return "missing-segment";
        case KvJointCode::DuplicateSegment: return "duplicate-segment";
        case KvJointCode::NonFinite:        return "non-finite";
        case KvJointCode::InvalidMetric:    return "invalid-metric";
        case KvJointCode::ImpossibleBudget: return "impossible-budget";
        case KvJointCode::Infeasible:       return "infeasible-budget";
        case KvJointCode::Tamper:           return "tamper";
        case KvJointCode::OverBudget:       return "over-budget";
    }
    return "unknown";
}

const char * kv_joint_code_reason(KvJointCode code) noexcept {
    switch (code) {
        case KvJointCode::Ok:               return "OK";
        case KvJointCode::InvalidConfig:    return "RED:invalid-config";
        case KvJointCode::InvalidArgument:  return "RED:invalid-argument";
        case KvJointCode::MissingInput:     return "NODATA:missing-input";
        case KvJointCode::MissingSegment:   return "NODATA:missing-segment";
        case KvJointCode::DuplicateSegment: return "RED:duplicate-segment";
        case KvJointCode::NonFinite:        return "RED:non-finite";
        case KvJointCode::InvalidMetric:    return "RED:invalid-metric";
        case KvJointCode::ImpossibleBudget: return "RED:impossible-budget";
        case KvJointCode::Infeasible:       return "RED:infeasible-budget";
        case KvJointCode::Tamper:           return "RED:tamper";
        case KvJointCode::OverBudget:       return "RED:over-budget";
    }
    return "RED:unknown";
}

bool kv_joint_reason_is_nodata(const std::string & reason) noexcept {
    return reason.rfind("NODATA:", 0) == 0;
}

bool kv_joint_reason_is_red(const std::string & reason) noexcept {
    return reason.rfind("RED:", 0) == 0;
}

const char * kv_joint_action_kind_name(KvJointActionKind kind) noexcept {
    switch (kind) {
        case KvJointActionKind::Protect:   return "protect";
        case KvJointActionKind::Compress:  return "compress";
        case KvJointActionKind::Spill:     return "spill";
        case KvJointActionKind::Recompute: return "recompute";
    }
    return "unknown";
}

const char * kv_joint_optimizer_name(KvJointOptimizer optimizer) noexcept {
    switch (optimizer) {
        case KvJointOptimizer::Greedy:          return "greedy";
        case KvJointOptimizer::LagrangianPrice: return "lagrangian";
        case KvJointOptimizer::DynamicProgram:  return "dynamic-program";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Anonymous helpers
// -----------------------------------------------------------------------------

namespace {

constexpr double kEps = 1e-12;

KvJointOutcome make_outcome(KvJointCode code) {
    KvJointOutcome o;
    o.code   = code;
    o.reason = kv_joint_code_reason(code);
    return o;
}

// ---------------------------- SHA-256 (FIPS 180-4) ---------------------------

inline uint32_t rotr32(uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_raw(const uint8_t * data, size_t len, uint8_t out[32]) {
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
            const uint32_t s0 = rotr32(w[i - 15u], 7) ^ rotr32(w[i - 15u], 18) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = rotr32(w[i - 2u], 17) ^ rotr32(w[i - 2u], 19) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (unsigned i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + K[i] + w[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t off = 0;
    while (len - off >= 64u) {
        compress(data + off);
        off += 64u;
    }
    uint8_t tail[128];
    const size_t rem = len - off;
    if (rem > 0) {
        std::memcpy(tail, data + off, rem);
    }
    tail[rem] = 0x80u;
    const size_t pad = ((rem + 1u + 8u + 63u) / 64u) * 64u;
    std::memset(tail + rem + 1u, 0, pad - rem - 1u - 8u);
    const uint64_t bits = uint64_t(len) * 8u;
    for (unsigned i = 0; i < 8; ++i) {
        tail[pad - 1u - i] = uint8_t(bits >> (8u * i));
    }
    for (size_t i = 0; i < pad; i += 64u) {
        compress(tail + i);
    }

    for (unsigned i = 0; i < 8; ++i) {
        out[4u * i + 0u] = uint8_t(h[i] >> 24);
        out[4u * i + 1u] = uint8_t(h[i] >> 16);
        out[4u * i + 2u] = uint8_t(h[i] >> 8);
        out[4u * i + 3u] = uint8_t(h[i]);
    }
}

std::string hex32(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string s(64, '0');
    for (unsigned i = 0; i < 32; ++i) {
        s[2u * i]     = kHex[digest[i] >> 4];
        s[2u * i + 1] = kHex[digest[i] & 0x0fu];
    }
    return s;
}

std::string sha256_hex_str(const std::string & bytes) {
    uint8_t digest[32];
    sha256_raw(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), digest);
    return hex32(digest);
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

// ---------------------- canonical locale-free formatting ----------------------

std::string fixed9(double v) {
    if (!std::isfinite(v)) {
        return "nan";
    }
    constexpr double kScale = 1e9;
    double scaled = v * kScale;
    if (scaled > 9.0e18) {
        scaled = 9.0e18;
    }
    if (scaled < -9.0e18) {
        scaled = -9.0e18;
    }
    const long long q = static_cast<long long>(std::llround(scaled));
    const bool neg = q < 0;
    const unsigned long long mag = neg ? (0ull - static_cast<unsigned long long>(q))
                                       : static_cast<unsigned long long>(q);
    const unsigned long long ip = mag / 1000000000ull;
    const unsigned long long fp = mag % 1000000000ull;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%llu.%09llu", neg ? "-" : "", ip, fp);
    return std::string(buf);
}

void append_field(std::string & out, const char * key, const std::string & value) {
    out += key;
    out += '=';
    out += value;
    out += '\n';
}

void append_field_u64(std::string & out, const char * key, uint64_t value) {
    append_field(out, key, std::to_string(value));
}

void append_field_u32(std::string & out, const char * key, uint32_t value) {
    append_field(out, key, std::to_string(value));
}

// ------------------------------- validation ---------------------------------

bool finite_nonneg(double v) {
    return std::isfinite(v) && v >= 0.0;
}

KvJointOutcome validate_config(const KvJointConfig & cfg) {
    if (cfg.dp_max_buckets < 16u || cfg.dp_max_buckets > 65536u) {
        return make_outcome(KvJointCode::InvalidConfig);
    }
    if (cfg.dp_front_cap < 1u || cfg.dp_front_cap > 64u) {
        return make_outcome(KvJointCode::InvalidConfig);
    }
    if (cfg.lagrange_steps < 1u || cfg.lagrange_steps > 256u) {
        return make_outcome(KvJointCode::InvalidConfig);
    }
    return make_outcome(KvJointCode::Ok);
}

KvJointOutcome validate_budget(const KvJointBudget & budget) {
    if (!std::isfinite(budget.min_quality) || budget.min_quality < 0.0 ||
        budget.min_quality > 1.0) {
        return make_outcome(KvJointCode::InvalidConfig);
    }
    if (!finite_nonneg(budget.max_latency)) {
        return make_outcome(KvJointCode::InvalidConfig);
    }
    if (budget.tenant_caps.size() > kKvJointMaxTenants) {
        return make_outcome(KvJointCode::InvalidConfig);
    }
    for (size_t i = 0; i < budget.tenant_caps.size(); ++i) {
        for (size_t j = i + 1; j < budget.tenant_caps.size(); ++j) {
            if (budget.tenant_caps[i].tenant == budget.tenant_caps[j].tenant) {
                return make_outcome(KvJointCode::InvalidConfig);
            }
        }
    }
    return make_outcome(KvJointCode::Ok);
}

KvJointOutcome validate_segments(const KvJointSegment * segments, size_t n) {
    if (n == 0) {
        return make_outcome(KvJointCode::MissingInput);
    }
    if (segments == nullptr) {
        return make_outcome(KvJointCode::InvalidArgument);
    }
    if (n > kKvJointMaxSegments) {
        return make_outcome(KvJointCode::InvalidArgument);
    }
    for (size_t i = 0; i < n; ++i) {
        const KvJointSegment & s = segments[i];
        if (!s.present) {
            return make_outcome(KvJointCode::MissingSegment);
        }
        if (s.raw_bytes == 0) {
            return make_outcome(KvJointCode::InvalidMetric);
        }
        if (!std::isfinite(s.importance)) {
            return make_outcome(KvJointCode::NonFinite);
        }
        if (s.importance <= 0.0) {
            return make_outcome(KvJointCode::InvalidMetric);
        }
        if (!std::isfinite(s.sensitivity)) {
            return make_outcome(KvJointCode::NonFinite);
        }
        if (s.sensitivity < 0.0) {
            return make_outcome(KvJointCode::InvalidMetric);
        }
        if (s.compression.size() > kKvJointMaxLevels) {
            return make_outcome(KvJointCode::InvalidMetric);
        }
        for (const KvJointLevel & level : s.compression) {
            if (!std::isfinite(level.error) || !std::isfinite(level.latency)) {
                return make_outcome(KvJointCode::NonFinite);
            }
            if (level.error < 0.0 || level.error > 1.0 || level.latency < 0.0 ||
                level.bytes > s.raw_bytes) {
                return make_outcome(KvJointCode::InvalidMetric);
            }
        }
        if (s.spill_resident_bytes > s.raw_bytes) {
            return make_outcome(KvJointCode::InvalidMetric);
        }
        if (!std::isfinite(s.spill_error) || !std::isfinite(s.spill_latency)) {
            return make_outcome(KvJointCode::NonFinite);
        }
        if (s.spill_error < 0.0 || s.spill_error > 1.0 || s.spill_latency < 0.0) {
            return make_outcome(KvJointCode::InvalidMetric);
        }
        if (!std::isfinite(s.recompute_latency) || s.recompute_latency < 0.0) {
            return std::isfinite(s.recompute_latency) ? make_outcome(KvJointCode::InvalidMetric)
                                                     : make_outcome(KvJointCode::NonFinite);
        }
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (segments[i].segment_id == segments[j].segment_id) {
                return make_outcome(KvJointCode::DuplicateSegment);
            }
        }
    }
    return make_outcome(KvJointCode::Ok);
}

// ---------------------------- action enumeration ----------------------------

struct Action {
    KvJointActionKind kind = KvJointActionKind::Protect;
    uint8_t level = 0;
    uint64_t bytes = 0;
    double error = 0.0;
    double latency = 0.0;
    uint32_t units = 0;
};

struct ActionFilter {
    bool allow_compress = true;
    bool allow_spill = true;
    bool allow_recompute = true;
};

struct SegmentPrep {
    const KvJointSegment * seg = nullptr;
    double weight = 0.0;
    std::vector<Action> actions;
};

bool action_dominates(const Action & a, const Action & b) {
    return a.bytes <= b.bytes && a.error <= b.error && a.latency <= b.latency &&
           a.units <= b.units;
}

bool action_strictly_better(const Action & a, const Action & b) {
    return a.bytes < b.bytes || a.error < b.error || a.latency < b.latency ||
           a.units < b.units;
}

void prune_actions(std::vector<Action> & actions) {
    std::vector<Action> kept;
    kept.reserve(actions.size());
    for (size_t i = 0; i < actions.size(); ++i) {
        bool dominated = false;
        for (size_t j = 0; j < actions.size(); ++j) {
            if (i == j || !action_dominates(actions[j], actions[i])) {
                continue;
            }
            if (action_strictly_better(actions[j], actions[i]) || j < i) {
                dominated = true;
                break;
            }
        }
        if (!dominated) {
            kept.push_back(actions[i]);
        }
    }
    actions.swap(kept);
}

std::vector<Action> build_actions(
        const KvJointSegment & s,
        const KvJointConfig & cfg,
        const ActionFilter & filter) {
    std::vector<Action> actions;

    Action protect;
    protect.kind = KvJointActionKind::Protect;
    protect.bytes = s.raw_bytes;
    protect.error = 0.0;
    protect.latency = 0.0;
    protect.units = 0;

    if (s.pinned && cfg.require_pinned_protect) {
        actions.push_back(protect);
        return actions;
    }

    actions.push_back(protect);

    if (filter.allow_compress) {
        for (size_t l = 0; l < s.compression.size(); ++l) {
            const KvJointLevel & level = s.compression[l];
            Action a;
            a.kind = KvJointActionKind::Compress;
            a.level = static_cast<uint8_t>(l);
            a.bytes = level.bytes;
            a.error = level.error;
            a.latency = level.latency;
            a.units = 0;
            actions.push_back(a);
        }
    }
    if (filter.allow_spill && cfg.allow_spill) {
        Action a;
        a.kind = KvJointActionKind::Spill;
        a.bytes = s.spill_resident_bytes;
        a.error = s.spill_error;
        a.latency = s.spill_latency;
        a.units = 0;
        actions.push_back(a);
    }
    if (filter.allow_recompute && cfg.allow_recompute) {
        Action a;
        a.kind = KvJointActionKind::Recompute;
        a.bytes = 0;
        a.error = 0.0;
        a.latency = s.recompute_latency;
        a.units = s.recompute_units;
        actions.push_back(a);
    }

    prune_actions(actions);
    return actions;
}

// Prepared segments are sorted by segment_id so every solver is canonical and
// independent of the caller's input order.
std::vector<SegmentPrep> prepare_segments(
        const KvJointSegment * segments,
        size_t n,
        const KvJointConfig & cfg,
        const ActionFilter & filter) {
    std::vector<const KvJointSegment *> order;
    order.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        order.push_back(&segments[i]);
    }
    std::sort(order.begin(), order.end(), [](const KvJointSegment * a, const KvJointSegment * b) {
        return a->segment_id < b->segment_id;
    });

    std::vector<SegmentPrep> preps;
    preps.reserve(n);
    for (const KvJointSegment * s : order) {
        SegmentPrep p;
        p.seg = s;
        p.weight = s->importance;
        p.actions = build_actions(*s, cfg, filter);
        preps.push_back(std::move(p));
    }
    return preps;
}

// ------------------------------ plan metrics --------------------------------

struct Totals {
    uint64_t bytes = 0;
    double error_sum = 0.0; // importance-weighted
    double latency = 0.0;
    uint32_t units = 0;
    double weight_sum = 0.0;
};

Totals compute_totals(
        const std::vector<SegmentPrep> & preps,
        const std::vector<uint32_t> & solution) {
    Totals t;
    for (size_t i = 0; i < preps.size(); ++i) {
        const Action & a = preps[i].actions[solution[i]];
        t.bytes += a.bytes;
        t.error_sum += preps[i].weight * a.error;
        t.latency += a.latency;
        t.units += a.units;
        t.weight_sum += preps[i].weight;
    }
    return t;
}

uint64_t tenant_bytes_of(
        const std::vector<SegmentPrep> & preps,
        const std::vector<uint32_t> & solution,
        uint32_t tenant) {
    uint64_t bytes = 0;
    for (size_t i = 0; i < preps.size(); ++i) {
        if (preps[i].seg->tenant == tenant) {
            bytes += preps[i].actions[solution[i]].bytes;
        }
    }
    return bytes;
}

bool within_caps(
        const std::vector<SegmentPrep> & preps,
        const std::vector<uint32_t> & solution,
        const KvJointBudget & budget,
        const Totals & totals) {
    if (totals.bytes > budget.max_resident_bytes) {
        return false;
    }
    if (totals.latency > budget.max_latency) {
        return false;
    }
    if (totals.units > budget.max_recompute_units) {
        return false;
    }
    for (const KvTenantByteCap & cap : budget.tenant_caps) {
        if (tenant_bytes_of(preps, solution, cap.tenant) > cap.max_bytes) {
            return false;
        }
    }
    return true;
}

// ------------------------------ repair passes -------------------------------

enum class RepairMetric { Bytes, Latency, Units };

// Finds the deterministic best move that strictly reduces the violated metric
// while keeping every other hard cap satisfied. Returns false when no such move
// exists.
bool repair_once(
        const std::vector<SegmentPrep> & preps,
        std::vector<uint32_t> & solution,
        const KvJointBudget & budget,
        RepairMetric metric,
        const uint32_t * tenant_filter) {
    Totals totals = compute_totals(preps, solution);
    std::vector<uint64_t> tenant_before;
    tenant_before.reserve(budget.tenant_caps.size());
    for (const KvTenantByteCap & cap : budget.tenant_caps) {
        tenant_before.push_back(tenant_bytes_of(preps, solution, cap.tenant));
    }

    bool found = false;
    size_t best_seg = 0;
    uint32_t best_alt = 0;
    double best_score = 0.0;
    double best_delta_err = 0.0;

    for (size_t i = 0; i < preps.size(); ++i) {
        if (tenant_filter != nullptr && preps[i].seg->tenant != *tenant_filter) {
            continue;
        }
        const Action & cur = preps[i].actions[solution[i]];
        for (size_t ai = 0; ai < preps[i].actions.size(); ++ai) {
            const Action & alt = preps[i].actions[ai];
            int64_t delta_bytes = int64_t(alt.bytes) - int64_t(cur.bytes);
            double delta_err = alt.error - cur.error;
            double delta_lat = alt.latency - cur.latency;
            int32_t delta_units = int32_t(alt.units) - int32_t(cur.units);

            double reduction = 0.0;
            switch (metric) {
                case RepairMetric::Bytes:   reduction = double(-delta_bytes); break;
                case RepairMetric::Latency: reduction = -delta_lat; break;
                case RepairMetric::Units:   reduction = double(-delta_units); break;
            }
            if (!(reduction > 0.0)) {
                continue;
            }

            // Never make an already-violated resource worse and never exceed
            // a satisfied hard limit: the metric being repaired strictly
            // decreases, the others are non-increasing relative to their
            // current (possibly over-budget) value.
            const uint64_t byte_limit = std::max(budget.max_resident_bytes, totals.bytes);
            const double lat_limit = std::max(budget.max_latency, totals.latency);
            const uint64_t unit_limit = std::max<uint64_t>(budget.max_recompute_units, totals.units);

            const int64_t new_bytes = int64_t(totals.bytes) + delta_bytes;
            const double new_lat = totals.latency + delta_lat;
            const int64_t new_units = int64_t(totals.units) + delta_units;
            if (new_bytes < 0 || uint64_t(new_bytes) > byte_limit) {
                continue;
            }
            if (new_lat > lat_limit + kEps || new_units < 0 ||
                uint64_t(new_units) > unit_limit) {
                continue;
            }
            bool tenant_ok = true;
            for (size_t k = 0; k < budget.tenant_caps.size(); ++k) {
                const KvTenantByteCap & cap = budget.tenant_caps[k];
                const uint64_t before = tenant_before[k];
                int64_t after = int64_t(before);
                if (preps[i].seg->tenant == cap.tenant) {
                    after += delta_bytes;
                }
                const uint64_t tenant_limit = std::max(cap.max_bytes, before);
                if (after < 0 || uint64_t(after) > tenant_limit) {
                    tenant_ok = false;
                    break;
                }
            }
            if (!tenant_ok) {
                continue;
            }

            const double score = delta_err / reduction;
            const bool better = !found || score < best_score - kEps ||
                                (std::fabs(score - best_score) <= kEps &&
                                 (delta_err < best_delta_err - kEps ||
                                  (std::fabs(delta_err - best_delta_err) <= kEps &&
                                   (preps[i].seg->segment_id < preps[best_seg].seg->segment_id ||
                                    (preps[i].seg->segment_id == preps[best_seg].seg->segment_id &&
                                     ai < best_alt)))));
            if (better) {
                found = true;
                best_seg = i;
                best_alt = static_cast<uint32_t>(ai);
                best_score = score;
                best_delta_err = delta_err;
            }
        }
    }

    if (!found) {
        return false;
    }
    solution[best_seg] = best_alt;
    return true;
}

bool repair_solution(
        const std::vector<SegmentPrep> & preps,
        std::vector<uint32_t> & solution,
        const KvJointBudget & budget) {
    // Each move strictly reduces the violated metric, but a move may shift the
    // pressure to another metric, so the loop is bounded and reports failure
    // instead of cycling.
    const size_t max_moves = preps.size() * 4 + 16;
    for (size_t move = 0; move < max_moves; ++move) {
        const Totals totals = compute_totals(preps, solution);

        if (totals.bytes > budget.max_resident_bytes) {
            if (!repair_once(preps, solution, budget, RepairMetric::Bytes, nullptr)) {
                return false;
            }
            continue;
        }
        bool tenant_over = false;
        for (const KvTenantByteCap & cap : budget.tenant_caps) {
            if (tenant_bytes_of(preps, solution, cap.tenant) > cap.max_bytes) {
                if (!repair_once(preps, solution, budget, RepairMetric::Bytes, &cap.tenant)) {
                    return false;
                }
                tenant_over = true;
                break;
            }
        }
        if (tenant_over) {
            continue;
        }
        if (totals.latency > budget.max_latency + kEps) {
            if (!repair_once(preps, solution, budget, RepairMetric::Latency, nullptr)) {
                return false;
            }
            continue;
        }
        if (totals.units > budget.max_recompute_units) {
            if (!repair_once(preps, solution, budget, RepairMetric::Units, nullptr)) {
                return false;
            }
            continue;
        }
        return true;
    }
    return false;
}

// --------------------------------- greedy -----------------------------------

std::vector<uint32_t> seed_minimum_bytes(const std::vector<SegmentPrep> & preps) {
    std::vector<uint32_t> solution(preps.size(), 0);
    for (size_t i = 0; i < preps.size(); ++i) {
        uint32_t best = 0;
        for (size_t ai = 1; ai < preps[i].actions.size(); ++ai) {
            const Action & a = preps[i].actions[ai];
            const Action & b = preps[i].actions[best];
            if (a.bytes < b.bytes ||
                (a.bytes == b.bytes && (a.error < b.error ||
                 (a.error == b.error && (a.latency < b.latency ||
                  (a.latency == b.latency && a.units < b.units)))))) {
                best = static_cast<uint32_t>(ai);
            }
        }
        solution[i] = best;
    }
    return solution;
}

std::vector<uint32_t> greedy_solution(
        const std::vector<SegmentPrep> & preps,
        const KvJointBudget & budget) {
    std::vector<uint32_t> solution = seed_minimum_bytes(preps);

    // Bring the seed inside every hard cap (byte, tenant, latency, units).
    if (!repair_solution(preps, solution, budget)) {
        return std::vector<uint32_t>();
    }

    // Climb on marginal error reduction per normalised cost.
    const double bytes_scale = double(std::max<uint64_t>(1, budget.max_resident_bytes));
    const double lat_scale = std::max(1e-9, budget.max_latency);
    const double unit_scale = double(std::max<uint32_t>(1, budget.max_recompute_units));

    for (;;) {
        Totals totals = compute_totals(preps, solution);
        std::vector<uint64_t> tenant_now;
        tenant_now.reserve(budget.tenant_caps.size());
        for (const KvTenantByteCap & cap : budget.tenant_caps) {
            tenant_now.push_back(tenant_bytes_of(preps, solution, cap.tenant));
        }
        bool found = false;
        size_t best_seg = 0;
        uint32_t best_alt = 0;
        double best_score = 0.0;
        double best_gain = 0.0;

        for (size_t i = 0; i < preps.size(); ++i) {
            const Action & cur = preps[i].actions[solution[i]];
            for (size_t ai = 0; ai < preps[i].actions.size(); ++ai) {
                const Action & alt = preps[i].actions[ai];
                const double delta_err = alt.error - cur.error;
                if (!(delta_err < -kEps)) {
                    continue;
                }
                const int64_t delta_bytes = int64_t(alt.bytes) - int64_t(cur.bytes);
                const double delta_lat = alt.latency - cur.latency;
                const int64_t delta_units = int64_t(alt.units) - int64_t(cur.units);

                const int64_t new_bytes = int64_t(totals.bytes) + delta_bytes;
                const double new_lat = totals.latency + delta_lat;
                const int64_t new_units = int64_t(totals.units) + delta_units;
                if (new_bytes < 0 || uint64_t(new_bytes) > budget.max_resident_bytes ||
                    new_lat > budget.max_latency + kEps || new_units < 0 ||
                    uint64_t(new_units) > budget.max_recompute_units) {
                    continue;
                }
                bool tenant_ok = true;
                for (size_t k = 0; k < budget.tenant_caps.size(); ++k) {
                    const KvTenantByteCap & cap = budget.tenant_caps[k];
                    int64_t after = int64_t(tenant_now[k]);
                    if (preps[i].seg->tenant == cap.tenant) {
                        after += delta_bytes;
                    }
                    if (after < 0 || uint64_t(after) > cap.max_bytes) {
                        tenant_ok = false;
                        break;
                    }
                }
                if (!tenant_ok) {
                    continue;
                }

                const double cost = std::max(0.0, double(delta_bytes)) / bytes_scale +
                                    std::max(0.0, delta_lat) / lat_scale +
                                    std::max(0.0, double(delta_units)) / unit_scale;
                const double gain = -delta_err;
                const double score = gain / (cost + 1e-9);
                const bool better = !found || score > best_score + kEps ||
                                    (std::fabs(score - best_score) <= kEps &&
                                     (gain > best_gain + kEps ||
                                      (std::fabs(gain - best_gain) <= kEps &&
                                       (preps[i].seg->segment_id < preps[best_seg].seg->segment_id ||
                                        (preps[i].seg->segment_id == preps[best_seg].seg->segment_id &&
                                         ai < best_alt)))));
                if (better) {
                    found = true;
                    best_seg = i;
                    best_alt = static_cast<uint32_t>(ai);
                    best_score = score;
                    best_gain = gain;
                }
            }
        }
        if (!found) {
            break;
        }
        solution[best_seg] = best_alt;
    }
    return solution;
}

// ------------------------------- dynamic program -----------------------------

struct FrontEntry {
    double error = 0.0;
    double latency = 0.0;
    uint32_t units = 0;
    uint16_t action = 0;
    uint16_t prev_slot = 0;
    uint32_t prev_bucket = 0;
};

void prune_front(std::vector<FrontEntry> & front, uint32_t front_cap) {
    if (front.size() <= 1) {
        return;
    }
    std::sort(front.begin(), front.end(), [](const FrontEntry & a, const FrontEntry & b) {
        if (a.error != b.error) return a.error < b.error;
        if (a.latency != b.latency) return a.latency < b.latency;
        if (a.units != b.units) return a.units < b.units;
        if (a.action != b.action) return a.action < b.action;
        if (a.prev_bucket != b.prev_bucket) return a.prev_bucket < b.prev_bucket;
        return a.prev_slot < b.prev_slot;
    });
    std::vector<FrontEntry> kept;
    kept.reserve(std::min<size_t>(front_cap, front.size()));
    for (const FrontEntry & e : front) {
        bool dominated = false;
        for (const FrontEntry & k : kept) {
            if (k.error <= e.error && k.latency <= e.latency && k.units <= e.units) {
                dominated = true;
                break;
            }
        }
        if (!dominated) {
            kept.push_back(e);
            if (kept.size() >= size_t(front_cap)) {
                break; // bounded frontier: documented approximation
            }
        }
    }
    front.swap(kept);
}

std::vector<uint32_t> dp_solution(
        const std::vector<SegmentPrep> & preps,
        const KvJointBudget & budget,
        const KvJointConfig & cfg) {
    const uint64_t cap = budget.max_resident_bytes;
    const uint64_t gran = cap <= cfg.dp_max_buckets
                              ? 1
                              : (cap + cfg.dp_max_buckets - 1) / cfg.dp_max_buckets;
    const size_t max_bucket = size_t(cap / gran);
    const size_t buckets = max_bucket + 1;

    // Quantized (rounded-up) bucket cost per action.
    std::vector<std::vector<uint32_t>> action_buckets(preps.size());
    for (size_t i = 0; i < preps.size(); ++i) {
        action_buckets[i].resize(preps[i].actions.size());
        for (size_t ai = 0; ai < preps[i].actions.size(); ++ai) {
            const uint64_t bytes = preps[i].actions[ai].bytes;
            const uint64_t q = (bytes + gran - 1) / gran;
            action_buckets[i][ai] = q > max_bucket ? uint32_t(max_bucket + 1) : uint32_t(q);
        }
    }

    using Layer = std::vector<std::vector<FrontEntry>>;
    std::vector<Layer> layers;
    layers.reserve(preps.size() + 1);

    Layer initial(buckets);
    initial[0].push_back(FrontEntry{});
    layers.push_back(std::move(initial));

    for (size_t i = 0; i < preps.size(); ++i) {
        Layer next(buckets);
        const Layer & prev = layers[i];
        for (size_t b = 0; b < buckets; ++b) {
            for (size_t slot = 0; slot < prev[b].size(); ++slot) {
                const FrontEntry & e = prev[b][slot];
                for (size_t ai = 0; ai < preps[i].actions.size(); ++ai) {
                    const uint32_t qb = action_buckets[i][ai];
                    if (qb > max_bucket) {
                        continue;
                    }
                    const size_t nb = b + qb;
                    if (nb > max_bucket) {
                        continue;
                    }
                    const Action & a = preps[i].actions[ai];
                    const double nl = e.latency + a.latency;
                    if (nl > budget.max_latency + kEps) {
                        continue;
                    }
                    const uint32_t nu = e.units + a.units;
                    if (nu > budget.max_recompute_units) {
                        continue;
                    }
                    FrontEntry ne;
                    ne.error = e.error + preps[i].weight * a.error;
                    ne.latency = nl;
                    ne.units = nu;
                    ne.action = static_cast<uint16_t>(ai);
                    ne.prev_slot = static_cast<uint16_t>(slot);
                    ne.prev_bucket = static_cast<uint32_t>(b);
                    next[nb].push_back(ne);
                }
            }
        }
        for (size_t b = 0; b < buckets; ++b) {
            prune_front(next[b], cfg.dp_front_cap);
        }
        layers.push_back(std::move(next));
    }

    // Deterministic best: (error, latency, bucket, slot).
    bool found = false;
    size_t best_bucket = 0;
    size_t best_slot = 0;
    const Layer & last = layers.back();
    for (size_t b = 0; b < buckets; ++b) {
        for (size_t s = 0; s < last[b].size(); ++s) {
            const FrontEntry & e = last[b][s];
            if (e.latency > budget.max_latency + kEps || e.units > budget.max_recompute_units) {
                continue;
            }
            const bool better = !found ||
                                e.error < last[best_bucket][best_slot].error - kEps ||
                                (std::fabs(e.error - last[best_bucket][best_slot].error) <= kEps &&
                                 (e.latency < last[best_bucket][best_slot].latency - kEps ||
                                  (std::fabs(e.latency - last[best_bucket][best_slot].latency) <= kEps &&
                                   (b < best_bucket || (b == best_bucket && s < best_slot)))));
            if (better) {
                found = true;
                best_bucket = b;
                best_slot = s;
            }
        }
    }
    if (!found) {
        return std::vector<uint32_t>();
    }

    std::vector<uint32_t> solution(preps.size(), 0);
    size_t b = best_bucket;
    size_t s = best_slot;
    for (size_t i = preps.size(); i-- > 0;) {
        const FrontEntry & e = layers[i + 1][b][s];
        solution[i] = e.action;
        b = e.prev_bucket;
        s = e.prev_slot;
    }
    return solution;
}

// -------------------------------- Lagrangian ---------------------------------

std::vector<uint32_t> lagrangian_solution(
        const std::vector<SegmentPrep> & preps,
        const KvJointBudget & budget,
        const KvJointConfig & cfg) {
    const double bytes_scale = double(std::max<uint64_t>(1, budget.max_resident_bytes));
    const double lat_scale = budget.max_latency > 0.0 ? budget.max_latency : 1.0;
    const double unit_scale = double(std::max<uint32_t>(1, budget.max_recompute_units));

    std::vector<uint32_t> best;
    double best_error = 0.0;
    bool best_ok = false;

    auto choose = [&](double price) {
        std::vector<uint32_t> sol(preps.size(), 0);
        for (size_t i = 0; i < preps.size(); ++i) {
            double best_cost = 0.0;
            for (size_t ai = 0; ai < preps[i].actions.size(); ++ai) {
                const Action & a = preps[i].actions[ai];
                const double cost = a.error + price * double(a.bytes) / bytes_scale +
                                    0.25 * a.latency / lat_scale +
                                    0.25 * double(a.units) / unit_scale;
                if (ai == 0 || cost < best_cost) {
                    best_cost = cost;
                    sol[i] = ai;
                }
            }
        }
        return sol;
    };

    double lo = 0.0;
    double hi = 8.0;
    for (uint32_t step = 0; step < cfg.lagrange_steps; ++step) {
        const double mid = 0.5 * (lo + hi);
        std::vector<uint32_t> sol = choose(mid);
        const Totals t = compute_totals(preps, sol);
        if (t.bytes > budget.max_resident_bytes) {
            lo = mid;
        } else {
            hi = mid;
            if (!best_ok || t.error_sum < best_error - kEps) {
                best = std::move(sol);
                best_error = t.error_sum;
                best_ok = true;
            }
        }
    }
    if (!best_ok) {
        best = choose(hi);
    }
    return best;
}

// ------------------------------- plan assembly -------------------------------

KvJointPlan build_plan(
        const std::vector<SegmentPrep> & preps,
        const std::vector<uint32_t> & solution,
        KvJointOptimizer optimizer,
        KvJointOutcome outcome,
        bool fallback_used) {
    KvJointPlan plan;
    plan.outcome = std::move(outcome);
    plan.optimizer = optimizer;
    plan.fallback_used = fallback_used;

    Totals totals = compute_totals(preps, solution);
    plan.choices.reserve(preps.size());
    for (size_t i = 0; i < preps.size(); ++i) {
        const Action & a = preps[i].actions[solution[i]];
        KvJointChoice c;
        c.segment_id = preps[i].seg->segment_id;
        c.kind = a.kind;
        c.level = a.level;
        c.bytes = a.bytes;
        c.error = a.error;
        c.latency = a.latency;
        c.recompute_units = a.units;
        plan.choices.push_back(c);

        switch (a.kind) {
            case KvJointActionKind::Protect:
                if (preps[i].seg->pinned) {
                    ++plan.pinned_protected;
                }
                break;
            case KvJointActionKind::Compress:  ++plan.compressed_segments; break;
            case KvJointActionKind::Spill:     ++plan.spilled_segments; break;
            case KvJointActionKind::Recompute: ++plan.recomputed_segments; break;
        }
    }

    plan.total_bytes = totals.bytes;
    plan.weighted_error = totals.weight_sum > 0.0 ? totals.error_sum / totals.weight_sum : 0.0;
    plan.quality = std::max(0.0, 1.0 - plan.weighted_error);
    plan.total_latency = totals.latency;
    plan.recompute_units = totals.units;

    plan.plan_sha256 = kv_joint_plan_sha256(plan);
    plan.receipt_sha256 = kv_joint_receipt_sha256(plan);
    return plan;
}

void seal_plan(KvJointPlan & plan) {
    plan.plan_sha256 = kv_joint_plan_sha256(plan);
    plan.receipt_sha256 = kv_joint_receipt_sha256(plan);
}

uint32_t lossless_action_index(const SegmentPrep & prep) {
    // Protect may have been pruned by an action that dominates it (same or
    // fewer bytes, no more latency/units, no more error). Pick the
    // lexicographically best (error, bytes, latency, units) action so the
    // fallback is always lossless (error 0) whenever one exists.
    uint32_t best = 0;
    for (size_t ai = 1; ai < prep.actions.size(); ++ai) {
        const Action & a = prep.actions[ai];
        const Action & b = prep.actions[best];
        if (a.error < b.error ||
            (a.error == b.error && (a.bytes < b.bytes ||
             (a.bytes == b.bytes && (a.latency < b.latency ||
              (a.latency == b.latency && a.units < b.units)))))) {
            best = static_cast<uint32_t>(ai);
        }
    }
    return best;
}

std::vector<uint32_t> protect_all_solution(const std::vector<SegmentPrep> & preps) {
    std::vector<uint32_t> solution(preps.size(), 0);
    for (size_t i = 0; i < preps.size(); ++i) {
        solution[i] = lossless_action_index(preps[i]);
    }
    return solution;
}

bool protect_all_fits(
        const std::vector<SegmentPrep> & preps,
        const KvJointBudget & budget) {
    const std::vector<uint32_t> solution = protect_all_solution(preps);
    const Totals totals = compute_totals(preps, solution);
    return within_caps(preps, solution, budget, totals);
}

// Checks that every segment has at least one action within the latency and
// recompute budgets on its own; otherwise no plan can exist.
bool every_segment_has_feasible_action(
        const std::vector<SegmentPrep> & preps,
        const KvJointBudget & budget) {
    for (const SegmentPrep & p : preps) {
        bool ok = false;
        for (const Action & a : p.actions) {
            if (a.latency <= budget.max_latency + kEps && a.units <= budget.max_recompute_units) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool minimum_bytes_feasible(
        const std::vector<SegmentPrep> & preps,
        const KvJointBudget & budget) {
    uint64_t total = 0;
    for (const SegmentPrep & p : preps) {
        uint64_t min_bytes = p.actions[0].bytes;
        for (const Action & a : p.actions) {
            min_bytes = std::min(min_bytes, a.bytes);
        }
        total += min_bytes;
    }
    if (total > budget.max_resident_bytes) {
        return false;
    }
    for (const KvTenantByteCap & cap : budget.tenant_caps) {
        uint64_t tenant_min = 0;
        for (const SegmentPrep & p : preps) {
            if (p.seg->tenant != cap.tenant) {
                continue;
            }
            uint64_t min_bytes = p.actions[0].bytes;
            for (const Action & a : p.actions) {
                min_bytes = std::min(min_bytes, a.bytes);
            }
            tenant_min += min_bytes;
        }
        if (tenant_min > cap.max_bytes) {
            return false;
        }
    }
    return true;
}

// Upper bound on the DP memory: entries = (n + 1) * buckets * front_cap.
bool dp_is_affordable(
        const std::vector<SegmentPrep> & preps,
        const KvJointBudget & budget,
        const KvJointConfig & cfg) {
    const uint64_t cap = budget.max_resident_bytes;
    const uint64_t gran = cap <= cfg.dp_max_buckets
                              ? 1
                              : (cap + cfg.dp_max_buckets - 1) / cfg.dp_max_buckets;
    const uint64_t buckets = cap / gran + 1;
    const uint64_t entries = uint64_t(preps.size() + 1) * buckets * cfg.dp_front_cap;
    return entries <= 2000000ull;
}

// --------------------------- synthetic trace helpers -------------------------

struct XorShift64 {
    uint64_t state = 0x9e3779b97f4a7c15ull;

    explicit XorShift64(uint64_t seed) : state(seed == 0 ? 0x9e3779b97f4a7c15ull : seed) {}

    uint64_t next() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 2685821657736338717ull;
    }

    double uniform() {
        return double(next() >> 11) * (1.0 / 9007199254740992.0);
    }

    uint32_t below(uint32_t bound) {
        return bound == 0 ? 0 : uint32_t(next() % bound);
    }
};

std::string canonical_segment(const KvJointSegment & s) {
    std::string out;
    append_field_u32(out, "id", s.segment_id);
    append_field_u32(out, "tenant", s.tenant);
    append_field(out, "pinned", s.pinned ? "1" : "0");
    append_field_u64(out, "raw", s.raw_bytes);
    append_field(out, "importance", fixed9(s.importance));
    append_field(out, "sensitivity", fixed9(s.sensitivity));
    append_field_u32(out, "age", s.age_steps);
    append_field_u32(out, "accesses", s.accesses);
    append_field_u32(out, "levels", uint32_t(s.compression.size()));
    for (const KvJointLevel & l : s.compression) {
        out += "  l=" + std::to_string(l.bits) + ";" + std::to_string(l.rank) + ";" +
               std::to_string(l.bytes) + ";" + fixed9(l.error) + ";" + fixed9(l.latency) + "\n";
    }
    append_field_u64(out, "spill_bytes", s.spill_resident_bytes);
    append_field(out, "spill_error", fixed9(s.spill_error));
    append_field(out, "spill_latency", fixed9(s.spill_latency));
    append_field(out, "recompute_latency", fixed9(s.recompute_latency));
    append_field_u32(out, "recompute_units", s.recompute_units);
    return out;
}

std::string canonical_budget(const KvJointBudget & b) {
    std::string out;
    append_field_u64(out, "cap", b.max_resident_bytes);
    append_field(out, "min_quality", fixed9(b.min_quality));
    append_field(out, "max_latency", fixed9(b.max_latency));
    append_field_u32(out, "max_units", b.max_recompute_units);
    append_field_u32(out, "tenants", uint32_t(b.tenant_caps.size()));
    for (const KvTenantByteCap & c : b.tenant_caps) {
        out += "  t=" + std::to_string(c.tenant) + ";" + std::to_string(c.max_bytes) + "\n";
    }
    return out;
}

} // namespace

// -----------------------------------------------------------------------------
// Public: canonical plan / receipt
// -----------------------------------------------------------------------------

std::string kv_joint_sha256_hex(const std::string & bytes) {
    return sha256_hex_str(bytes);
}

std::string kv_joint_plan_canonical(const KvJointPlan & plan) {
    std::string out;
    append_field(out, "magic", "KVJOINT-PLAN-1");
    append_field_u32(out, "version", kKvJointPolicyVersion);
    append_field(out, "optimizer", kv_joint_optimizer_name(plan.optimizer));
    append_field(out, "fallback", plan.fallback_used ? "1" : "0");
    append_field(out, "code", std::to_string(int32_t(plan.outcome.code)));
    append_field(out, "reason", plan.outcome.reason);
    append_field_u32(out, "n", uint32_t(plan.choices.size()));
    for (const KvJointChoice & c : plan.choices) {
        out += "c=" + std::to_string(c.segment_id) + ";" +
               kv_joint_action_kind_name(c.kind) + ";" + std::to_string(c.level) + ";" +
               std::to_string(c.bytes) + ";" + fixed9(c.error) + ";" + fixed9(c.latency) + ";" +
               std::to_string(c.recompute_units) + "\n";
    }
    append_field_u64(out, "total_bytes", plan.total_bytes);
    append_field(out, "weighted_error", fixed9(plan.weighted_error));
    append_field(out, "quality", fixed9(plan.quality));
    append_field(out, "total_latency", fixed9(plan.total_latency));
    append_field_u32(out, "recompute_units", plan.recompute_units);
    append_field_u32(out, "pinned", plan.pinned_protected);
    append_field_u32(out, "compressed", plan.compressed_segments);
    append_field_u32(out, "spilled", plan.spilled_segments);
    append_field_u32(out, "recomputed", plan.recomputed_segments);
    return out;
}

std::string kv_joint_plan_sha256(const KvJointPlan & plan) {
    return sha256_hex_str(kv_joint_plan_canonical(plan));
}

std::string kv_joint_receipt_sha256(const KvJointPlan & plan) {
    return sha256_hex_str("KVJOINT-RECEIPT-1\n" + kv_joint_plan_canonical(plan) + "\n");
}

KvJointOutcome verify_joint_plan_receipt(const KvJointPlan & plan) {
    if (!is_hex64(plan.plan_sha256) || !is_hex64(plan.receipt_sha256)) {
        return make_outcome(KvJointCode::Tamper);
    }
    if (plan.plan_sha256 != kv_joint_plan_sha256(plan)) {
        return make_outcome(KvJointCode::Tamper);
    }
    if (plan.receipt_sha256 != kv_joint_receipt_sha256(plan)) {
        return make_outcome(KvJointCode::Tamper);
    }

    // Structural invariants.
    uint32_t prev_id = 0;
    bool first = true;
    uint64_t bytes = 0;
    double latency = 0.0;
    uint32_t units = 0;
    uint32_t pinned = 0, compressed = 0, spilled = 0, recomputed = 0;
    for (const KvJointChoice & c : plan.choices) {
        if (!first && c.segment_id <= prev_id) {
            return make_outcome(KvJointCode::Tamper);
        }
        first = false;
        prev_id = c.segment_id;
        if (!std::isfinite(c.error) || !std::isfinite(c.latency) || c.error < 0.0 ||
            c.error > 1.0 || c.latency < 0.0) {
            return make_outcome(KvJointCode::Tamper);
        }
        bytes += c.bytes;
        latency += c.latency;
        units += c.recompute_units;
        switch (c.kind) {
            case KvJointActionKind::Protect:   ++pinned; break;
            case KvJointActionKind::Compress:  ++compressed; break;
            case KvJointActionKind::Spill:     ++spilled; break;
            case KvJointActionKind::Recompute: ++recomputed; break;
        }
    }
    if (bytes != plan.total_bytes || units != plan.recompute_units ||
        std::fabs(latency - plan.total_latency) > 1e-9 ||
        !std::isfinite(plan.weighted_error) || plan.weighted_error < 0.0 ||
        plan.weighted_error > 1.0 + 1e-9 || !std::isfinite(plan.quality) ||
        std::fabs(plan.quality - std::max(0.0, 1.0 - plan.weighted_error)) > 1e-9) {
        return make_outcome(KvJointCode::Tamper);
    }
    // pinned_protected is not derivable without the segment input (a Protect
    // choice is not necessarily pinned); audit_joint_plan() checks it.
    (void) pinned;
    if (compressed != plan.compressed_segments ||
        spilled != plan.spilled_segments || recomputed != plan.recomputed_segments) {
        return make_outcome(KvJointCode::Tamper);
    }
    return make_outcome(KvJointCode::Ok);
}

KvJointOutcome audit_joint_plan(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointPlan & plan) {
    std::vector<uint32_t> ids;
    ids.reserve(segments.size());
    for (const KvJointSegment & s : segments) {
        ids.push_back(s.segment_id);
    }
    std::sort(ids.begin(), ids.end());

    if (plan.choices.size() != segments.size()) {
        return make_outcome(KvJointCode::Tamper);
    }

    uint64_t total_bytes = 0;
    double error_sum = 0.0;
    double weight_sum = 0.0;
    double latency = 0.0;
    uint32_t units = 0;
    std::vector<uint32_t> choice_tenants;
    choice_tenants.reserve(plan.choices.size());
    uint32_t pinned_protected = 0;

    for (size_t i = 0; i < plan.choices.size(); ++i) {
        const KvJointChoice & c = plan.choices[i];
        if (c.segment_id != ids[i]) {
            return make_outcome(KvJointCode::Tamper);
        }
        const KvJointSegment * seg = nullptr;
        for (const KvJointSegment & s : segments) {
            if (s.segment_id == c.segment_id) {
                seg = &s;
                break;
            }
        }
        if (seg == nullptr) {
            return make_outcome(KvJointCode::Tamper);
        }
        choice_tenants.push_back(seg->tenant);
        if (seg->pinned && c.kind == KvJointActionKind::Protect) {
            ++pinned_protected;
        }

        bool legal = false;
        if (c.kind == KvJointActionKind::Protect) {
            legal = c.level == 0 && c.bytes == seg->raw_bytes && c.error == 0.0 &&
                    c.latency == 0.0 && c.recompute_units == 0;
        } else if (c.kind == KvJointActionKind::Compress) {
            if (c.level < seg->compression.size()) {
                const KvJointLevel & l = seg->compression[c.level];
                legal = c.bytes == l.bytes && c.error == l.error && c.latency == l.latency &&
                        c.recompute_units == 0;
            }
        } else if (c.kind == KvJointActionKind::Spill) {
            legal = c.bytes == seg->spill_resident_bytes && c.error == seg->spill_error &&
                    c.latency == seg->spill_latency && c.recompute_units == 0;
        } else {
            legal = c.bytes == 0 && c.error == 0.0 && c.latency == seg->recompute_latency &&
                    c.recompute_units == seg->recompute_units;
        }
        if (!legal) {
            return make_outcome(KvJointCode::Tamper);
        }

        total_bytes += c.bytes;
        error_sum += seg->importance * c.error;
        weight_sum += seg->importance;
        latency += c.latency;
        units += c.recompute_units;
    }

    const double weighted_error = weight_sum > 0.0 ? error_sum / weight_sum : 0.0;
    if (pinned_protected != plan.pinned_protected) {
        return make_outcome(KvJointCode::Tamper);
    }
    if (total_bytes != plan.total_bytes ||
        std::fabs(weighted_error - plan.weighted_error) > 1e-9 ||
        std::fabs(latency - plan.total_latency) > 1e-9 || units != plan.recompute_units) {
        return make_outcome(KvJointCode::Tamper);
    }

    if (total_bytes > budget.max_resident_bytes || latency > budget.max_latency + kEps ||
        units > budget.max_recompute_units ||
        plan.quality + kEps < budget.min_quality) {
        return make_outcome(KvJointCode::OverBudget);
    }
    for (const KvTenantByteCap & cap : budget.tenant_caps) {
        uint64_t tenant = 0;
        for (size_t i = 0; i < plan.choices.size(); ++i) {
            if (choice_tenants[i] == cap.tenant) {
                tenant += plan.choices[i].bytes;
            }
        }
        if (tenant > cap.max_bytes) {
            return make_outcome(KvJointCode::OverBudget);
        }
    }
    return make_outcome(KvJointCode::Ok);
}

// -----------------------------------------------------------------------------
// Internal: one solver path shared by the policy and the controls
// -----------------------------------------------------------------------------

namespace {

KvJointPlan plan_restricted(
        const KvJointSegment * segments,
        size_t n_segments,
        const KvJointBudget & budget,
        const KvJointConfig & config,
        const ActionFilter & filter) {
    KvJointOutcome outcome = validate_segments(segments, n_segments);
    if (!outcome.ok()) {
        KvJointPlan failed;
        failed.outcome = std::move(outcome);
        failed.optimizer = config.optimizer;
        seal_plan(failed);
        return failed;
    }
    outcome = validate_config(config);
    if (!outcome.ok()) {
        KvJointPlan failed;
        failed.outcome = std::move(outcome);
        failed.optimizer = config.optimizer;
        seal_plan(failed);
        return failed;
    }
    outcome = validate_budget(budget);
    if (!outcome.ok()) {
        KvJointPlan failed;
        failed.outcome = std::move(outcome);
        failed.optimizer = config.optimizer;
        seal_plan(failed);
        return failed;
    }

    const std::vector<SegmentPrep> preps =
            prepare_segments(segments, n_segments, config, filter);

    if (!minimum_bytes_feasible(preps, budget) || !every_segment_has_feasible_action(preps, budget)) {
        KvJointPlan failed;
        failed.outcome = make_outcome(KvJointCode::ImpossibleBudget);
        failed.optimizer = config.optimizer;
        seal_plan(failed);
        return failed;
    }

    KvJointOptimizer used = config.optimizer;
    std::vector<uint32_t> solution;
    switch (used) {
        case KvJointOptimizer::DynamicProgram:
            if (!dp_is_affordable(preps, budget, config)) {
                used = KvJointOptimizer::Greedy;
                solution = greedy_solution(preps, budget);
            } else {
                solution = dp_solution(preps, budget, config);
            }
            break;
        case KvJointOptimizer::Greedy:
            solution = greedy_solution(preps, budget);
            break;
        case KvJointOptimizer::LagrangianPrice:
            solution = lagrangian_solution(preps, budget, config);
            break;
    }

    bool solved = !solution.empty() && repair_solution(preps, solution, budget);
    if (!solved && used != KvJointOptimizer::Greedy) {
        // The DP ignores per-tenant caps while optimising, so its tenant repair
        // can fail on a tight latency budget. The greedy seed is minimum-byte
        // (hence tenant-feasible) and repairs latency/units first, so it is a
        // deterministic second chance before the lossless fallback.
        std::vector<uint32_t> alt = greedy_solution(preps, budget);
        if (!alt.empty() && repair_solution(preps, alt, budget)) {
            solution = std::move(alt);
            used = KvJointOptimizer::Greedy;
            solved = true;
        }
    }
    if (!solved) {
        // Best-effort: fall back to the lossless plan when it fits.
        if (protect_all_fits(preps, budget)) {
            return build_plan(preps, protect_all_solution(preps), used,
                              make_outcome(KvJointCode::Ok), true);
        }
        KvJointPlan failed;
        failed.outcome = make_outcome(KvJointCode::Infeasible);
        failed.optimizer = used;
        seal_plan(failed);
        return failed;
    }

    KvJointPlan plan = build_plan(preps, solution, used, make_outcome(KvJointCode::Ok), false);

    if (plan.quality + kEps < budget.min_quality) {
        if (protect_all_fits(preps, budget)) {
            return build_plan(preps, protect_all_solution(preps), used,
                              make_outcome(KvJointCode::Ok), true);
        }
        plan.outcome = make_outcome(KvJointCode::Infeasible);
        seal_plan(plan);
        return plan;
    }

    const Totals totals = compute_totals(preps, solution);
    if (!within_caps(preps, solution, budget, totals)) {
        plan.outcome = make_outcome(KvJointCode::OverBudget);
        seal_plan(plan);
    }
    return plan;
}

} // namespace

// -----------------------------------------------------------------------------
// Public: joint policy
// -----------------------------------------------------------------------------

KvJointPlan plan_joint_kv(
        const KvJointSegment * segments,
        size_t n_segments,
        const KvJointBudget & budget,
        const KvJointConfig & config) {
    return plan_restricted(segments, n_segments, budget, config, ActionFilter{});
}

KvJointPlan plan_joint_kv(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config) {
    return plan_restricted(segments.data(), segments.size(), budget, config, ActionFilter{});
}

// -----------------------------------------------------------------------------
// Public: controls
// -----------------------------------------------------------------------------

KvJointPlan control_compress_only(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config) {
    KvJointConfig cfg = config;
    cfg.allow_spill = false;
    cfg.allow_recompute = false;
    ActionFilter filter;
    filter.allow_spill = false;
    filter.allow_recompute = false;
    return plan_restricted(segments.data(), segments.size(), budget, cfg, filter);
}

KvJointPlan control_evict_only(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config) {
    KvJointConfig cfg = config;
    cfg.allow_spill = true;
    cfg.allow_recompute = false;
    ActionFilter filter;
    filter.allow_compress = false;
    filter.allow_recompute = false;
    return plan_restricted(segments.data(), segments.size(), budget, cfg, filter);
}

KvJointPlan control_uniform_compression(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config) {
    KvJointOutcome outcome = validate_segments(segments.data(), segments.size());
    if (!outcome.ok()) {
        KvJointPlan failed;
        failed.outcome = std::move(outcome);
        seal_plan(failed);
        return failed;
    }
    outcome = validate_budget(budget);
    if (!outcome.ok()) {
        KvJointPlan failed;
        failed.outcome = std::move(outcome);
        seal_plan(failed);
        return failed;
    }

    std::vector<const KvJointSegment *> order;
    order.reserve(segments.size());
    for (const KvJointSegment & s : segments) {
        order.push_back(&s);
    }
    std::sort(order.begin(), order.end(), [](const KvJointSegment * a, const KvJointSegment * b) {
        return a->segment_id < b->segment_id;
    });

    uint32_t max_levels = 0;
    for (const KvJointSegment * s : order) {
        max_levels = std::max<uint32_t>(max_levels, uint32_t(s->compression.size()));
    }

    KvJointPlan last;
    for (uint32_t level = 0; level <= max_levels; ++level) {
        KvJointPlan plan;
        plan.optimizer = config.optimizer;
        plan.outcome = make_outcome(KvJointCode::Ok);

        uint64_t bytes = 0;
        double error_sum = 0.0;
        double weight_sum = 0.0;
        double latency = 0.0;
        uint32_t units = 0;

        for (const KvJointSegment * s : order) {
            KvJointChoice c;
            c.segment_id = s->segment_id;
            if (s->pinned && config.require_pinned_protect) {
                c.kind = KvJointActionKind::Protect;
                c.bytes = s->raw_bytes;
            } else if (!s->compression.empty()) {
                const uint32_t index = std::min<uint32_t>(level, uint32_t(s->compression.size() - 1));
                const KvJointLevel & l = s->compression[index];
                c.kind = KvJointActionKind::Compress;
                c.level = static_cast<uint8_t>(index);
                c.bytes = l.bytes;
                c.error = l.error;
                c.latency = l.latency;
            } else {
                c.kind = KvJointActionKind::Protect;
                c.bytes = s->raw_bytes;
            }
            bytes += c.bytes;
            error_sum += s->importance * c.error;
            weight_sum += s->importance;
            latency += c.latency;
            units += c.recompute_units;
            if (c.kind == KvJointActionKind::Protect) {
                if (s->pinned) {
                    ++plan.pinned_protected;
                }
            } else if (c.kind == KvJointActionKind::Compress) {
                ++plan.compressed_segments;
            } else if (c.kind == KvJointActionKind::Spill) {
                ++plan.spilled_segments;
            } else {
                ++plan.recomputed_segments;
            }
            plan.choices.push_back(c);
        }

        plan.total_bytes = bytes;
        plan.weighted_error = weight_sum > 0.0 ? error_sum / weight_sum : 0.0;
        plan.quality = std::max(0.0, 1.0 - plan.weighted_error);
        plan.total_latency = latency;
        plan.recompute_units = units;
        seal_plan(plan);
        last = plan;

        const bool fits = bytes <= budget.max_resident_bytes &&
                          latency <= budget.max_latency + kEps &&
                          units <= budget.max_recompute_units;
        bool tenant_ok = true;
        for (const KvTenantByteCap & cap : budget.tenant_caps) {
            uint64_t tenant = 0;
            for (const KvJointChoice & c : plan.choices) {
                for (const KvJointSegment * s : order) {
                    if (s->segment_id == c.segment_id && s->tenant == cap.tenant) {
                        tenant += c.bytes;
                        break;
                    }
                }
            }
            if (tenant > cap.max_bytes) {
                tenant_ok = false;
                break;
            }
        }
        if (fits && tenant_ok && plan.quality + kEps >= budget.min_quality) {
            return plan;
        }
    }

    last.outcome = last.total_bytes > budget.max_resident_bytes
                           ? make_outcome(KvJointCode::ImpossibleBudget)
                           : make_outcome(KvJointCode::Infeasible);
    seal_plan(last);
    return last;
}

KvJointControlComparison compare_joint_vs_controls(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config) {
    KvJointControlComparison cmp;
    cmp.joint = plan_joint_kv(segments, budget, config);
    cmp.compress_only = control_compress_only(segments, budget, config);
    cmp.evict_only = control_evict_only(segments, budget, config);
    cmp.uniform = control_uniform_compression(segments, budget, config);

    if (!cmp.joint.outcome.ok()) {
        cmp.outcome = cmp.joint.outcome;
        return cmp;
    }

    double best = std::numeric_limits<double>::infinity();
    bool any_control = false;
    for (const KvJointPlan * p : {&cmp.compress_only, &cmp.evict_only, &cmp.uniform}) {
        if (p->outcome.ok()) {
            best = std::min(best, p->weighted_error);
            any_control = true;
        }
    }
    if (!any_control) {
        cmp.outcome = make_outcome(KvJointCode::Infeasible);
        return cmp;
    }
    cmp.best_control_weighted_error = best;
    cmp.joint_weighted_error_delta = cmp.joint.weighted_error - best;
    cmp.joint_error_not_worse = cmp.joint.weighted_error <= best + 1e-12;
    cmp.joint_strictly_better = cmp.joint.weighted_error < best - 1e-12;
    cmp.all_plans_within_byte_cap = cmp.joint.total_bytes <= budget.max_resident_bytes;
    for (const KvJointPlan * p : {&cmp.compress_only, &cmp.evict_only, &cmp.uniform}) {
        if (p->outcome.ok() && p->total_bytes > budget.max_resident_bytes) {
            cmp.all_plans_within_byte_cap = false;
        }
    }
    cmp.outcome = make_outcome(KvJointCode::Ok);
    return cmp;
}

// -----------------------------------------------------------------------------
// Public: synthetic trace
// -----------------------------------------------------------------------------

KvJointOutcome build_synthetic_kv_joint_trace(
        const KvJointSyntheticConfig & config,
        KvJointSyntheticTrace & out) {
    out = KvJointSyntheticTrace{};
    out.config = config;

    if (config.num_segments < 4 || config.num_segments > kKvJointMaxSegments ||
        config.num_tenants < 1 || config.num_tenants > kKvJointMaxTenants ||
        config.num_levels < 1 || config.num_levels > kKvJointMaxLevels ||
        config.pinned_count > config.num_segments || config.base_segment_bytes == 0 ||
        !std::isfinite(config.byte_budget_fraction) ||
        config.byte_budget_fraction <= 0.0 || config.byte_budget_fraction > 1.0 ||
        !std::isfinite(config.tenant_budget_fraction) ||
        config.tenant_budget_fraction <= 0.0 || config.tenant_budget_fraction > 1.0 ||
        !std::isfinite(config.min_quality) || config.min_quality < 0.0 ||
        config.min_quality > 1.0 || !finite_nonneg(config.latency_budget)) {
        out.outcome = make_outcome(KvJointCode::InvalidConfig);
        return out.outcome;
    }

    XorShift64 rng(config.seed);
    std::vector<KvJointSegment> segments;
    segments.reserve(config.num_segments);

    for (uint32_t i = 0; i < config.num_segments; ++i) {
        KvJointSegment s;
        s.segment_id = i;
        s.tenant = i % config.num_tenants;
        s.raw_bytes = config.base_segment_bytes * uint64_t(1 + rng.below(3));
        s.importance = 0.05 + 0.95 * rng.uniform();
        s.sensitivity = 2.0 * rng.uniform();
        s.age_steps = rng.below(64);
        s.accesses = rng.below(128);
        s.pinned = false;

        for (uint32_t l = 0; l < config.num_levels; ++l) {
            static const double kErrorMult[8] = {0.15, 0.5, 1.2, 2.6, 4.0, 5.5, 7.0, 9.0};
            static const uint8_t kBits[8] = {8, 4, 2, 1, 1, 1, 1, 1};
            KvJointLevel level;
            level.bits = kBits[std::min<uint32_t>(l, 7)];
            level.rank = (l % 2 == 1) ? (128u >> std::min<uint32_t>(l / 2, 4)) : 0u;
            level.bytes = s.raw_bytes / (2ull << std::min<uint32_t>(l, 6));
            if (level.bytes == 0) {
                level.bytes = 1;
            }
            const double base = 0.02 + 0.10 * s.sensitivity;
            level.error = std::min(0.95, std::max(0.0, base * kErrorMult[std::min<uint32_t>(l, 7)]));
            level.latency = double(s.raw_bytes) / 1.0e6 * (0.5 + 0.25 * double(l));
            s.compression.push_back(level);
        }

        s.spill_resident_bytes = 0;
        s.spill_error = std::min(0.95, 0.15 + 0.40 * s.importance + 0.10 * rng.uniform());
        s.spill_latency = double(s.raw_bytes) / 1.0e6 * 2.0 + 0.25;
        s.recompute_latency = double(s.raw_bytes) / 1.0e6 * 8.0 + 0.5;
        s.recompute_units = 1u + uint32_t(s.raw_bytes / (2ull * config.base_segment_bytes));
        segments.push_back(std::move(s));
    }

    // Pin the highest-importance segments (deterministic tie-break by id).
    std::vector<uint32_t> order(segments.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<uint32_t>(i);
    }
    std::sort(order.begin(), order.end(), [&segments](uint32_t a, uint32_t b) {
        if (segments[a].importance != segments[b].importance) {
            return segments[a].importance > segments[b].importance;
        }
        return segments[a].segment_id < segments[b].segment_id;
    });
    for (uint32_t i = 0; i < config.pinned_count; ++i) {
        segments[order[i]].pinned = true;
    }

    uint64_t protect_all = 0;
    uint64_t pinned_all = 0;
    for (const KvJointSegment & s : segments) {
        protect_all += s.raw_bytes;
        if (s.pinned) {
            pinned_all += s.raw_bytes;
        }
    }
    uint64_t cap = uint64_t(std::ceil(config.byte_budget_fraction * double(protect_all)));
    cap = std::max(cap, pinned_all);
    cap = std::min(cap, protect_all);

    KvJointBudget budget;
    budget.max_resident_bytes = cap;
    budget.min_quality = config.min_quality;
    budget.max_latency = config.latency_budget;
    budget.max_recompute_units = config.max_recompute_units;

    for (uint32_t t = 0; t < config.num_tenants; ++t) {
        uint64_t tenant_protect = 0;
        uint64_t tenant_pinned = 0;
        for (const KvJointSegment & s : segments) {
            if (s.tenant == t) {
                tenant_protect += s.raw_bytes;
                if (s.pinned) {
                    tenant_pinned += s.raw_bytes;
                }
            }
        }
        uint64_t tenant_cap = uint64_t(std::ceil(config.tenant_budget_fraction * double(tenant_protect)));
        tenant_cap = std::max(tenant_cap, tenant_pinned);
        tenant_cap = std::min(tenant_cap, tenant_protect);
        KvTenantByteCap c;
        c.tenant = t;
        c.max_bytes = tenant_cap;
        budget.tenant_caps.push_back(c);
    }

    out.segments = std::move(segments);
    out.budget = std::move(budget);
    out.outcome = make_outcome(KvJointCode::Ok);
    out.trace_sha256 = kv_joint_trace_sha256(out);
    return out.outcome;
}

std::string kv_joint_trace_sha256(const KvJointSyntheticTrace & trace) {
    std::string out;
    append_field(out, "magic", "KVJOINT-TRACE-1");
    append_field_u32(out, "segments", uint32_t(trace.segments.size()));
    for (const KvJointSegment & s : trace.segments) {
        out += "segment\n";
        out += canonical_segment(s);
    }
    out += "budget\n";
    out += canonical_budget(trace.budget);
    return sha256_hex_str(out);
}

KvJointOutcome verify_synthetic_kv_joint_trace(const KvJointSyntheticTrace & trace) {
    if (trace.segments.empty()) {
        return make_outcome(KvJointCode::MissingInput);
    }
    const KvJointOutcome outcome = validate_segments(trace.segments.data(), trace.segments.size());
    if (!outcome.ok()) {
        return outcome;
    }
    if (trace.trace_sha256 != kv_joint_trace_sha256(trace)) {
        return make_outcome(KvJointCode::Tamper);
    }
    return make_outcome(KvJointCode::Ok);
}

} // namespace kvjoint
} // namespace cyber_llama
