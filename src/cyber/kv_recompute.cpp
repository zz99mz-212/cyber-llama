// Clean-room deterministic selective KV recomputation / refresh prototype (R191).
// Synthetic-only metrics; classical CPU; C++17 standard library only.

#include "cyber_llama/kv_recompute.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cyber_llama {
namespace kv_recompute {
namespace {

// -----------------------------------------------------------------------------
// Small deterministic helpers
// -----------------------------------------------------------------------------

struct SplitMix64 {
    uint64_t state;

    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    double next_double() {
        // 53 random bits mapped to [0, 1).
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double next_signed() {
        return 2.0 * next_double() - 1.0;
    }
};

KvRecomputeOutcome make_outcome(KvRecomputeCode code) {
    KvRecomputeOutcome o;
    o.code = code;
    o.reason = kv_recompute_code_reason(code);
    return o;
}

KvRecomputeOutcome ok_outcome() {
    return make_outcome(KvRecomputeCode::Ok);
}

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (clean-room)
// -----------------------------------------------------------------------------

uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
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
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (uint32_t i = 0; i < 16; ++i) {
        const size_t o = static_cast<size_t>(i) * 4u;
        w[i] = (static_cast<uint32_t>(block[o]) << 24u) |
               (static_cast<uint32_t>(block[o + 1]) << 16u) |
               (static_cast<uint32_t>(block[o + 2]) << 8u) |
               static_cast<uint32_t>(block[o + 3]);
    }
    for (uint32_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;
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

std::string sha256_hex_bytes(const uint8_t * data, size_t len) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

    if (data != nullptr) {
        size_t offset = 0;
        while (len - offset >= 64u) {
            sha256_transform(state, data + offset);
            offset += 64u;
        }
    }

    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    size_t tail_len = 0;
    if (data != nullptr && len > 0) {
        // Re-read the remaining bytes from the final partial block.
        const size_t full = len - (len % 64u);
        tail_len = len - full;
        if (tail_len > 0) {
            std::memcpy(tail, data + full, tail_len);
        }
    }
    tail[tail_len++] = 0x80u;
    if (tail_len > 56u) {
        sha256_transform(state, tail);
        std::memset(tail, 0, 64u);
        tail_len = 0;
    }
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    for (uint32_t i = 0; i < 8; ++i) {
        tail[56u + i] = static_cast<uint8_t>((bit_len >> (56u - 8u * i)) & 0xffu);
    }
    sha256_transform(state, tail);

    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (uint32_t i = 0; i < 8; ++i) {
        for (uint32_t j = 0; j < 4; ++j) {
            const uint8_t byte = static_cast<uint8_t>((state[i] >> (24u - 8u * j)) & 0xffu);
            out[static_cast<size_t>(i * 4u + j) * 2u] = hex[byte >> 4u];
            out[static_cast<size_t>(i * 4u + j) * 2u + 1u] = hex[byte & 0x0fu];
        }
    }
    return out;
}

std::string sha256_hex_string(const std::string & s) {
    return sha256_hex_bytes(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}

// -----------------------------------------------------------------------------
// Canonical binary serialization for receipts
// -----------------------------------------------------------------------------

void append_u8(std::string & out, uint8_t v) {
    out.push_back(static_cast<char>(v));
}

void append_u32(std::string & out, uint32_t v) {
    for (uint32_t i = 0; i < 4; ++i) {
        out.push_back(static_cast<char>((v >> (8u * i)) & 0xffu));
    }
}

void append_i32(std::string & out, int32_t v) {
    append_u32(out, static_cast<uint32_t>(v));
}

void append_u64(std::string & out, uint64_t v) {
    for (uint32_t i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>((v >> (8u * i)) & 0xffu));
    }
}

void append_bool(std::string & out, bool v) {
    append_u8(out, v ? 1u : 0u);
}

void append_string(std::string & out, const std::string & s) {
    append_u32(out, static_cast<uint32_t>(s.size()));
    out.append(s);
}

void append_double_bits(std::string & out, double v) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v), "double must be 64-bit");
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64(out, bits);
}

void append_float_bits(std::string & out, float v) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v), "float must be 32-bit");
    std::memcpy(&bits, &v, sizeof(bits));
    append_u32(out, bits);
}

void append_vector_u32(std::string & out, const std::vector<uint32_t> & v) {
    append_u32(out, static_cast<uint32_t>(v.size()));
    for (uint32_t x : v) {
        append_u32(out, x);
    }
}

void append_vector_float_bits(std::string & out, const std::vector<float> & v) {
    append_u32(out, static_cast<uint32_t>(v.size()));
    for (float x : v) {
        append_float_bits(out, x);
    }
}

void append_config(std::string & out, const SyntheticKvConfig & cfg) {
    append_u32(out, cfg.num_tokens);
    append_u32(out, cfg.dim);
    append_u32(out, cfg.num_queries);
    append_u32(out, cfg.refresh_budget);
    append_u32(out, cfg.planted_errors);
    append_u32(out, cfg.pinned_count);
    append_u32(out, cfg.num_groups);
    append_u32(out, cfg.max_per_group);
    append_u32(out, cfg.cooldown_steps);
    append_u32(out, cfg.seed);
    append_double_bits(out, cfg.background_noise);
    append_double_bits(out, cfg.planted_noise);
    append_double_bits(out, cfg.refresh_cost_units);
}

void append_comparison(std::string & out, const SyntheticComparison & c) {
    append_string(out, c.label);
    append_i32(out, static_cast<int32_t>(c.outcome.code));
    append_string(out, c.outcome.reason);
    append_double_bits(out, c.quality.mean_rel_output_error);
    append_double_bits(out, c.quality.max_rel_output_error);
    append_double_bits(out, c.quality.mean_attention_l1);
    append_vector_u32(out, c.refreshed_token_pos);
    append_u32(out, c.refreshed_count);
    append_u32(out, c.budget_limit);
    append_double_bits(out, c.refresh_cost_units);
    append_bool(out, c.within_budget);
}

// -----------------------------------------------------------------------------
// Validation and planner internals
// -----------------------------------------------------------------------------

KvRecomputeOutcome validate_recompute_config(const KvRecomputeConfig & cfg) {
    if (cfg.max_refresh_entries > kKvRecomputeHardMaxEntries) {
        return make_outcome(KvRecomputeCode::OverBudget);
    }
    if (cfg.cooldown_steps > kKvRecomputeHardMaxEntries) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    const double weights[4] = {
        cfg.error_weight, cfg.salience_weight, cfg.drift_weight, cfg.recency_weight};
    for (double w : weights) {
        if (!std::isfinite(w)) {
            return make_outcome(KvRecomputeCode::NonFinite);
        }
        if (w < 0.0 || w > 1e12) {
            return make_outcome(KvRecomputeCode::InvalidConfig);
        }
    }
    if (!std::isfinite(cfg.min_score_threshold)) {
        return make_outcome(KvRecomputeCode::NonFinite);
    }
    if (cfg.min_score_threshold < 0.0 || cfg.min_score_threshold > 1e12) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    return ok_outcome();
}

RefreshPlan failed_plan(KvRecomputeCode code, uint32_t budget_limit) {
    RefreshPlan plan;
    plan.outcome = make_outcome(code);
    plan.budget_limit = budget_limit;
    plan.plan_sha256 = compute_plan_sha256(plan);
    return plan;
}

struct Candidate {
    size_t index;
    uint32_t token_pos;
    double score;
    double error_impact;
    double error;
};

bool candidate_better(const Candidate & a, const Candidate & b) {
    if (a.score != b.score) {
        return a.score > b.score;
    }
    if (a.error_impact != b.error_impact) {
        return a.error_impact > b.error_impact;
    }
    if (a.error != b.error) {
        return a.error > b.error;
    }
    return a.token_pos < b.token_pos;
}

// -----------------------------------------------------------------------------
// Synthetic fixture internals
// -----------------------------------------------------------------------------

KvRecomputeOutcome validate_synthetic_config(const SyntheticKvConfig & cfg) {
    if (cfg.num_tokens == 0) {
        return make_outcome(KvRecomputeCode::MissingEntry);
    }
    if (cfg.num_tokens > kKvRecomputeHardMaxEntries) {
        return make_outcome(KvRecomputeCode::OverBudget);
    }
    if (cfg.dim == 0 || cfg.dim > kKvRecomputeHardMaxDim) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    if (cfg.num_queries == 0 || cfg.num_queries > kKvRecomputeHardMaxQueries) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    if (cfg.refresh_budget > cfg.num_tokens ||
        cfg.refresh_budget > kKvRecomputeHardMaxEntries) {
        return make_outcome(KvRecomputeCode::OverBudget);
    }
    if (cfg.planted_errors > cfg.num_tokens) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    if (cfg.pinned_count > cfg.planted_errors) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    if (cfg.pinned_count > cfg.refresh_budget) {
        return make_outcome(KvRecomputeCode::OverBudget);
    }
    if (cfg.num_groups == 0 || cfg.num_groups > cfg.num_tokens) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    if (cfg.cooldown_steps > kKvRecomputeHardMaxEntries) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    if (!std::isfinite(cfg.background_noise) ||
        !std::isfinite(cfg.planted_noise) ||
        !std::isfinite(cfg.refresh_cost_units)) {
        return make_outcome(KvRecomputeCode::NonFinite);
    }
    if (cfg.background_noise < 0.0 || cfg.planted_noise < 0.0 ||
        cfg.refresh_cost_units < 0.0) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    return ok_outcome();
}

std::vector<double> compute_relative_attention_mass(
        const std::vector<float> & exact_k,
        const std::vector<float> & queries,
        uint32_t n_tokens,
        uint32_t dim,
        uint32_t n_queries) {
    std::vector<double> mass(n_tokens, 0.0);
    std::vector<double> scores(n_tokens, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    for (uint32_t qi = 0; qi < n_queries; ++qi) {
        const float * q = queries.data() + static_cast<size_t>(qi) * dim;
        double max_score = -std::numeric_limits<double>::infinity();
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const float * k = exact_k.data() + static_cast<size_t>(t) * dim;
            double dot = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                dot += static_cast<double>(q[d]) * static_cast<double>(k[d]);
            }
            scores[t] = dot * scale;
            if (scores[t] > max_score) {
                max_score = scores[t];
            }
        }
        double sum = 0.0;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            scores[t] = std::exp(scores[t] - max_score);
            sum += scores[t];
        }
        if (sum > 0.0) {
            for (uint32_t t = 0; t < n_tokens; ++t) {
                mass[t] += scores[t] / sum;
            }
        }
    }
    const double inv_q = 1.0 / static_cast<double>(n_queries);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        // Relative mass: 1.0 corresponds to uniform attention over tokens.
        mass[t] *= inv_q * static_cast<double>(n_tokens);
    }
    return mass;
}

// -----------------------------------------------------------------------------
// Random control permutation
// -----------------------------------------------------------------------------

std::vector<uint32_t> random_refresh_selection(
        uint32_t n_tokens,
        uint32_t budget,
        uint32_t seed) {
    std::vector<uint32_t> positions(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        positions[i] = i;
    }
    SplitMix64 rng(static_cast<uint64_t>(seed) ^ 0xd1b54a32d192ed03ull);
    for (uint32_t i = n_tokens; i > 1; --i) {
        const uint32_t j = static_cast<uint32_t>(rng.next_u64() % static_cast<uint64_t>(i));
        std::swap(positions[i - 1], positions[j]);
    }
    const uint32_t count = std::min(budget, n_tokens);
    positions.resize(count);
    std::sort(positions.begin(), positions.end());
    return positions;
}

} // namespace

// -----------------------------------------------------------------------------
// Public status helpers
// -----------------------------------------------------------------------------

const char * kv_recompute_code_name(KvRecomputeCode code) noexcept {
    switch (code) {
        case KvRecomputeCode::Ok:              return "Ok";
        case KvRecomputeCode::InvalidConfig:   return "InvalidConfig";
        case KvRecomputeCode::InvalidArgument: return "InvalidArgument";
        case KvRecomputeCode::MissingEntry:    return "MissingEntry";
        case KvRecomputeCode::DuplicateEntry:  return "DuplicateEntry";
        case KvRecomputeCode::NonFinite:       return "NonFinite";
        case KvRecomputeCode::InvalidEstimate: return "InvalidEstimate";
        case KvRecomputeCode::OverBudget:      return "OverBudget";
        case KvRecomputeCode::Tamper:          return "Tamper";
    }
    return "Unknown";
}

const char * kv_recompute_code_reason(KvRecomputeCode code) noexcept {
    switch (code) {
        case KvRecomputeCode::Ok:              return "OK";
        case KvRecomputeCode::InvalidConfig:   return "RED:invalid-config";
        case KvRecomputeCode::InvalidArgument: return "RED:invalid-argument";
        case KvRecomputeCode::MissingEntry:    return "NODATA:missing-entry";
        case KvRecomputeCode::DuplicateEntry:  return "RED:duplicate-entry";
        case KvRecomputeCode::NonFinite:       return "RED:non-finite";
        case KvRecomputeCode::InvalidEstimate: return "RED:invalid-estimate";
        case KvRecomputeCode::OverBudget:      return "RED:over-budget";
        case KvRecomputeCode::Tamper:          return "RED:tamper";
    }
    return "RED:unknown";
}

bool reason_is_nodata(const std::string & reason) noexcept {
    return reason == "NODATA" || reason.rfind("NODATA:", 0) == 0;
}

bool reason_is_red(const std::string & reason) noexcept {
    return reason == "RED" || reason.rfind("RED:", 0) == 0;
}

// -----------------------------------------------------------------------------
// Refresh planner
// -----------------------------------------------------------------------------

std::string compute_plan_sha256(const RefreshPlan & plan) {
    std::string bytes;
    bytes.reserve(128);
    append_string(bytes, std::string("KVRP-v1"));
    append_u32(bytes, kKvRecomputeVersion);
    append_i32(bytes, static_cast<int32_t>(plan.outcome.code));
    append_string(bytes, plan.outcome.reason);
    append_vector_u32(bytes, plan.selected_token_pos);
    append_vector_u32(bytes, plan.selected_indices);
    append_u32(bytes, plan.budget_used);
    append_u32(bytes, plan.budget_limit);
    append_u32(bytes, plan.pinned_selected);
    append_u32(bytes, plan.skipped_cooldown);
    append_u32(bytes, plan.skipped_diversity);
    append_u32(bytes, plan.skipped_budget);
    append_u32(bytes, plan.skipped_below_threshold);
    return sha256_hex_string(bytes);
}

RefreshPlan plan_kv_refresh(
        const CompressedKvEntry * entries,
        size_t n_entries,
        const KvRecomputeConfig & cfg) {
    if (entries == nullptr && n_entries > 0) {
        return failed_plan(KvRecomputeCode::InvalidArgument, cfg.max_refresh_entries);
    }
    if (n_entries > kKvRecomputeHardMaxEntries) {
        return failed_plan(KvRecomputeCode::OverBudget, cfg.max_refresh_entries);
    }
    KvRecomputeOutcome cfg_oc = validate_recompute_config(cfg);
    if (!cfg_oc.ok()) {
        return failed_plan(cfg_oc.code, cfg.max_refresh_entries);
    }
    if (n_entries == 0) {
        return failed_plan(KvRecomputeCode::MissingEntry, cfg.max_refresh_entries);
    }

    std::unordered_set<uint32_t> seen_positions;
    seen_positions.reserve(n_entries * 2u);
    uint32_t pinned_count = 0;
    for (size_t i = 0; i < n_entries; ++i) {
        const CompressedKvEntry & e = entries[i];
        if (!e.present) {
            return failed_plan(KvRecomputeCode::MissingEntry, cfg.max_refresh_entries);
        }
        if (!std::isfinite(e.salience) || !std::isfinite(e.error_estimate) ||
            !std::isfinite(e.attention_mass) || !std::isfinite(e.attention_drift)) {
            return failed_plan(KvRecomputeCode::NonFinite, cfg.max_refresh_entries);
        }
        if (e.salience < 0.0f || e.error_estimate < 0.0f ||
            e.attention_mass < 0.0f || e.attention_drift < 0.0f) {
            return failed_plan(KvRecomputeCode::InvalidEstimate, cfg.max_refresh_entries);
        }
        if (!seen_positions.insert(e.token_pos).second) {
            return failed_plan(KvRecomputeCode::DuplicateEntry, cfg.max_refresh_entries);
        }
        if (e.pinned) {
            ++pinned_count;
        }
    }

    if (pinned_count > cfg.max_refresh_entries) {
        return failed_plan(KvRecomputeCode::OverBudget, cfg.max_refresh_entries);
    }

    RefreshPlan plan;
    plan.budget_limit = cfg.max_refresh_entries;
    plan.pinned_selected = pinned_count;

    std::vector<std::pair<uint32_t, uint32_t>> selected; // (token_pos, input index)
    selected.reserve(cfg.max_refresh_entries);

    // Pinned anchors are mandatory, exempt from cooldown and diversity caps.
    for (size_t i = 0; i < n_entries; ++i) {
        if (entries[i].pinned) {
            selected.emplace_back(entries[i].token_pos, static_cast<uint32_t>(i));
        }
    }

    std::vector<Candidate> candidates;
    candidates.reserve(n_entries);
    for (size_t i = 0; i < n_entries; ++i) {
        const CompressedKvEntry & e = entries[i];
        if (e.pinned) {
            continue;
        }
        if (e.cooldown_remaining > 0) {
            ++plan.skipped_cooldown;
            continue;
        }
        const double err = static_cast<double>(e.error_estimate);
        const double attn = static_cast<double>(e.attention_mass);
        const double drift = static_cast<double>(e.attention_drift);
        const double age = static_cast<double>(e.age_steps);
        const double error_impact = err * (1.0 + attn) * (1.0 + cfg.drift_weight * drift);
        const double score = cfg.error_weight * error_impact +
                             cfg.salience_weight * static_cast<double>(e.salience) +
                             cfg.recency_weight / (1.0 + age);
        if (!std::isfinite(score)) {
            return failed_plan(KvRecomputeCode::NonFinite, cfg.max_refresh_entries);
        }
        if (score < cfg.min_score_threshold) {
            ++plan.skipped_below_threshold;
            continue;
        }
        candidates.push_back(
                Candidate{i, e.token_pos, score, error_impact, err});
    }

    std::sort(candidates.begin(), candidates.end(), candidate_better);

    uint32_t remaining = cfg.max_refresh_entries - pinned_count;
    std::unordered_map<uint32_t, uint32_t> group_counts;
    for (const Candidate & c : candidates) {
        if (remaining == 0) {
            ++plan.skipped_budget;
            continue;
        }
        const uint32_t group = entries[c.index].diversity_group;
        if (cfg.max_per_group > 0) {
            auto it = group_counts.find(group);
            const uint32_t used = (it == group_counts.end()) ? 0u : it->second;
            if (used >= cfg.max_per_group) {
                ++plan.skipped_diversity;
                continue;
            }
        }
        selected.emplace_back(c.token_pos, static_cast<uint32_t>(c.index));
        ++group_counts[group];
        --remaining;
    }

    std::sort(selected.begin(), selected.end(),
              [](const std::pair<uint32_t, uint32_t> & a,
                 const std::pair<uint32_t, uint32_t> & b) {
                  if (a.first != b.first) {
                      return a.first < b.first;
                  }
                  return a.second < b.second;
              });

    plan.selected_token_pos.reserve(selected.size());
    plan.selected_indices.reserve(selected.size());
    for (const auto & p : selected) {
        plan.selected_token_pos.push_back(p.first);
        plan.selected_indices.push_back(p.second);
    }
    plan.budget_used = static_cast<uint32_t>(selected.size());
    plan.outcome = ok_outcome();
    plan.plan_sha256 = compute_plan_sha256(plan);
    return plan;
}

RefreshPlan plan_kv_refresh(
        const std::vector<CompressedKvEntry> & entries,
        const KvRecomputeConfig & cfg) {
    return plan_kv_refresh(entries.data(), entries.size(), cfg);
}

KvRecomputeOutcome verify_plan_receipt(const RefreshPlan & plan) {
    const std::string expected = compute_plan_sha256(plan);
    if (expected != plan.plan_sha256) {
        return make_outcome(KvRecomputeCode::Tamper);
    }
    if (!plan.outcome.ok()) {
        if (!plan.selected_token_pos.empty() ||
            !plan.selected_indices.empty() ||
            plan.budget_used != 0 ||
            plan.pinned_selected != 0) {
            return make_outcome(KvRecomputeCode::Tamper);
        }
        return ok_outcome();
    }
    if (plan.selected_token_pos.size() != plan.selected_indices.size()) {
        return make_outcome(KvRecomputeCode::Tamper);
    }
    if (plan.budget_used != plan.selected_token_pos.size()) {
        return make_outcome(KvRecomputeCode::Tamper);
    }
    if (plan.budget_used > plan.budget_limit) {
        return make_outcome(KvRecomputeCode::Tamper);
    }
    if (plan.pinned_selected > plan.budget_used) {
        return make_outcome(KvRecomputeCode::Tamper);
    }
    std::unordered_set<uint32_t> seen_positions;
    std::unordered_set<uint32_t> seen_indices;
    for (size_t i = 0; i < plan.selected_token_pos.size(); ++i) {
        if (i > 0 && plan.selected_token_pos[i - 1] >= plan.selected_token_pos[i]) {
            return make_outcome(KvRecomputeCode::Tamper);
        }
        if (!seen_positions.insert(plan.selected_token_pos[i]).second) {
            return make_outcome(KvRecomputeCode::Tamper);
        }
        if (!seen_indices.insert(plan.selected_indices[i]).second) {
            return make_outcome(KvRecomputeCode::Tamper);
        }
    }
    return ok_outcome();
}

KvRecomputeOutcome update_refresh_cooldowns(
        std::vector<CompressedKvEntry> & entries,
        const RefreshPlan & plan,
        uint32_t cooldown_steps) {
    if (cooldown_steps > kKvRecomputeHardMaxEntries) {
        return make_outcome(KvRecomputeCode::InvalidConfig);
    }
    KvRecomputeOutcome verified = verify_plan_receipt(plan);
    if (!verified.ok()) {
        return verified;
    }
    if (!plan.outcome.ok()) {
        return plan.outcome;
    }
    if (plan.selected_indices.size() != plan.selected_token_pos.size()) {
        return make_outcome(KvRecomputeCode::Tamper);
    }
    std::unordered_set<uint32_t> seen_indices;
    seen_indices.reserve(plan.selected_indices.size() * 2u + 1u);
    for (size_t i = 0; i < plan.selected_indices.size(); ++i) {
        const uint32_t idx = plan.selected_indices[i];
        if (idx >= entries.size()) {
            return make_outcome(KvRecomputeCode::InvalidArgument);
        }
        if (!seen_indices.insert(idx).second) {
            return make_outcome(KvRecomputeCode::DuplicateEntry);
        }
        if (entries[idx].token_pos != plan.selected_token_pos[i]) {
            return make_outcome(KvRecomputeCode::Tamper);
        }
    }

    for (CompressedKvEntry & e : entries) {
        if (e.cooldown_remaining > 0) {
            --e.cooldown_remaining;
        }
    }
    for (uint32_t idx : plan.selected_indices) {
        entries[idx].cooldown_remaining = cooldown_steps;
    }
    return ok_outcome();
}

// -----------------------------------------------------------------------------
// Synthetic fixture
// -----------------------------------------------------------------------------

std::string compute_fixture_sha256(const SyntheticKvFixture & fixture) {
    std::string bytes;
    append_string(bytes, std::string("KVSF-v1"));
    append_u32(bytes, kKvRecomputeVersion);
    append_config(bytes, fixture.config);
    append_i32(bytes, static_cast<int32_t>(fixture.outcome.code));
    append_string(bytes, fixture.outcome.reason);
    append_u32(bytes, static_cast<uint32_t>(fixture.entries.size()));
    for (const CompressedKvEntry & e : fixture.entries) {
        append_u32(bytes, e.token_pos);
        append_float_bits(bytes, e.salience);
        append_float_bits(bytes, e.error_estimate);
        append_float_bits(bytes, e.attention_mass);
        append_float_bits(bytes, e.attention_drift);
        append_u32(bytes, e.age_steps);
        append_u32(bytes, e.cooldown_remaining);
        append_u32(bytes, e.diversity_group);
        append_bool(bytes, e.pinned);
        append_bool(bytes, e.present);
    }
    append_vector_float_bits(bytes, fixture.exact_k);
    append_vector_float_bits(bytes, fixture.exact_v);
    append_vector_float_bits(bytes, fixture.approx_k);
    append_vector_float_bits(bytes, fixture.approx_v);
    append_vector_float_bits(bytes, fixture.queries);
    append_vector_u32(bytes, fixture.planted_token_pos);
    append_vector_u32(bytes, fixture.pinned_token_pos);
    return sha256_hex_string(bytes);
}

KvRecomputeOutcome verify_synthetic_fixture(const SyntheticKvFixture & fixture) {
    if (compute_fixture_sha256(fixture) != fixture.fixture_sha256) {
        return make_outcome(KvRecomputeCode::Tamper);
    }
    if (!fixture.outcome.ok()) {
        return fixture.outcome;
    }
    return ok_outcome();
}

KvRecomputeOutcome build_synthetic_kv_fixture(
        const SyntheticKvConfig & cfg,
        SyntheticKvFixture & out) {
    out = SyntheticKvFixture{};
    out.config = cfg;
    KvRecomputeOutcome cfg_oc = validate_synthetic_config(cfg);
    if (!cfg_oc.ok()) {
        out.outcome = cfg_oc;
        out.fixture_sha256 = compute_fixture_sha256(out);
        return out.outcome;
    }

    const uint32_t n = cfg.num_tokens;
    const uint32_t dim = cfg.dim;
    const size_t cells = static_cast<size_t>(n) * dim;

    // Choose evenly spaced planted error positions (rotated by seed).
    if (cfg.planted_errors > 0) {
        const uint32_t offset = cfg.seed % n;
        for (uint32_t i = 0; i < cfg.planted_errors; ++i) {
            const uint32_t pos = static_cast<uint32_t>(
                    (static_cast<uint64_t>(offset) +
                     (static_cast<uint64_t>(i) * n) / cfg.planted_errors) % n);
            out.planted_token_pos.push_back(pos);
        }
        std::sort(out.planted_token_pos.begin(), out.planted_token_pos.end());
        out.planted_token_pos.erase(
                std::unique(out.planted_token_pos.begin(), out.planted_token_pos.end()),
                out.planted_token_pos.end());
    }
    const size_t actual_planted = std::min<size_t>(out.planted_token_pos.size(),
                                                   cfg.planted_errors);
    out.planted_token_pos.resize(actual_planted);
    for (uint32_t i = 0; i < cfg.pinned_count && i < out.planted_token_pos.size(); ++i) {
        out.pinned_token_pos.push_back(out.planted_token_pos[i]);
    }

    std::vector<uint8_t> is_planted(n, 0);
    for (uint32_t pos : out.planted_token_pos) {
        is_planted[pos] = 1;
    }
    std::vector<uint8_t> is_pinned(n, 0);
    for (uint32_t pos : out.pinned_token_pos) {
        is_pinned[pos] = 1;
    }

    SplitMix64 rng_data(static_cast<uint64_t>(cfg.seed) * 0x9e3779b97f4a7c15ull + 1ull);
    SplitMix64 rng_noise(static_cast<uint64_t>(cfg.seed) * 0xbf58476d1ce4e5b9ull + 2ull);
    SplitMix64 rng_meta(static_cast<uint64_t>(cfg.seed) * 0x94d049bb133111ebull + 3ull);

    out.exact_k.resize(cells);
    out.exact_v.resize(cells);
    for (size_t i = 0; i < cells; ++i) {
        out.exact_k[i] = static_cast<float>(rng_data.next_signed());
        out.exact_v[i] = static_cast<float>(rng_data.next_signed());
    }
    out.queries.resize(static_cast<size_t>(cfg.num_queries) * dim);
    for (size_t i = 0; i < out.queries.size(); ++i) {
        out.queries[i] = static_cast<float>(0.75 * rng_data.next_signed());
    }

    out.approx_k.resize(cells);
    out.approx_v.resize(cells);
    for (uint32_t t = 0; t < n; ++t) {
        const double scale = is_planted[t] ? cfg.planted_noise : cfg.background_noise;
        for (uint32_t d = 0; d < dim; ++d) {
            const size_t idx = static_cast<size_t>(t) * dim + d;
            out.approx_k[idx] = static_cast<float>(
                    static_cast<double>(out.exact_k[idx]) + scale * rng_noise.next_signed());
            out.approx_v[idx] = static_cast<float>(
                    static_cast<double>(out.exact_v[idx]) + scale * rng_noise.next_signed());
        }
    }

    std::vector<double> rel_mass = compute_relative_attention_mass(
            out.exact_k, out.queries, n, dim, cfg.num_queries);

    out.entries.resize(n);
    for (uint32_t t = 0; t < n; ++t) {
        double sum_sq = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            const size_t idx = static_cast<size_t>(t) * dim + d;
            const double dk = static_cast<double>(out.approx_k[idx]) -
                              static_cast<double>(out.exact_k[idx]);
            const double dv = static_cast<double>(out.approx_v[idx]) -
                              static_cast<double>(out.exact_v[idx]);
            sum_sq += dk * dk + dv * dv;
        }
        const float error_est = static_cast<float>(
                std::sqrt(sum_sq / static_cast<double>(2u * dim)));

        CompressedKvEntry e;
        e.token_pos = t;
        e.salience = static_cast<float>(0.05 + 0.9 * rng_meta.next_double());
        e.error_estimate = error_est;
        e.attention_mass = static_cast<float>(rel_mass[t]);
        e.attention_drift = static_cast<float>(0.25 * rng_meta.next_double());
        e.age_steps = static_cast<uint32_t>(rng_meta.next_u64() % 128ull);
        e.cooldown_remaining = 0;
        e.diversity_group = static_cast<uint32_t>(
                (static_cast<uint64_t>(t) * cfg.num_groups) / n);
        e.pinned = (is_pinned[t] != 0);
        e.present = true;
        if (e.pinned) {
            e.salience = std::max(e.salience, 0.9f);
        }
        out.entries[t] = e;
    }

    out.outcome = ok_outcome();
    out.fixture_sha256 = compute_fixture_sha256(out);
    return out.outcome;
}

// -----------------------------------------------------------------------------
// Attention proxy and refresh application
// -----------------------------------------------------------------------------

KvRecomputeOutcome evaluate_attention_proxy(
        const float * exact_k,
        const float * exact_v,
        const float * approx_k,
        const float * approx_v,
        const float * queries,
        uint32_t n_tokens,
        uint32_t dim,
        uint32_t n_queries,
        AttentionProxyQuality & out) {
    out = AttentionProxyQuality{};
    if (exact_k == nullptr || exact_v == nullptr || approx_k == nullptr ||
        approx_v == nullptr || queries == nullptr) {
        return make_outcome(KvRecomputeCode::InvalidArgument);
    }
    if (n_tokens == 0 || dim == 0 || n_queries == 0) {
        return make_outcome(KvRecomputeCode::InvalidArgument);
    }
    if (n_tokens > kKvRecomputeHardMaxEntries ||
        dim > kKvRecomputeHardMaxDim ||
        n_queries > kKvRecomputeHardMaxQueries) {
        return make_outcome(KvRecomputeCode::OverBudget);
    }

    const size_t kv_cells = static_cast<size_t>(n_tokens) * dim;
    const size_t q_cells = static_cast<size_t>(n_queries) * dim;
    for (size_t i = 0; i < kv_cells; ++i) {
        if (!std::isfinite(exact_k[i]) || !std::isfinite(exact_v[i]) ||
            !std::isfinite(approx_k[i]) || !std::isfinite(approx_v[i])) {
            return make_outcome(KvRecomputeCode::NonFinite);
        }
    }
    for (size_t i = 0; i < q_cells; ++i) {
        if (!std::isfinite(queries[i])) {
            return make_outcome(KvRecomputeCode::NonFinite);
        }
    }

    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<double> p_exact(n_tokens, 0.0);
    std::vector<double> p_approx(n_tokens, 0.0);
    std::vector<double> out_exact(dim, 0.0);
    std::vector<double> out_approx(dim, 0.0);

    double sum_rel = 0.0;
    double max_rel = 0.0;
    double sum_l1 = 0.0;

    for (uint32_t qi = 0; qi < n_queries; ++qi) {
        const float * q = queries + static_cast<size_t>(qi) * dim;
        double max_exact = -std::numeric_limits<double>::infinity();
        double max_approx = -std::numeric_limits<double>::infinity();
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const float * ke = exact_k + static_cast<size_t>(t) * dim;
            const float * ka = approx_k + static_cast<size_t>(t) * dim;
            double dot_e = 0.0;
            double dot_a = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                dot_e += static_cast<double>(q[d]) * static_cast<double>(ke[d]);
                dot_a += static_cast<double>(q[d]) * static_cast<double>(ka[d]);
            }
            p_exact[t] = dot_e * scale;
            p_approx[t] = dot_a * scale;
            if (p_exact[t] > max_exact) {
                max_exact = p_exact[t];
            }
            if (p_approx[t] > max_approx) {
                max_approx = p_approx[t];
            }
        }
        double sum_e = 0.0;
        double sum_a = 0.0;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            p_exact[t] = std::exp(p_exact[t] - max_exact);
            p_approx[t] = std::exp(p_approx[t] - max_approx);
            sum_e += p_exact[t];
            sum_a += p_approx[t];
        }
        if (!(sum_e > 0.0) || !(sum_a > 0.0)) {
            return make_outcome(KvRecomputeCode::NonFinite);
        }
        std::fill(out_exact.begin(), out_exact.end(), 0.0);
        std::fill(out_approx.begin(), out_approx.end(), 0.0);
        double l1 = 0.0;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const double pe = p_exact[t] / sum_e;
            const double pa = p_approx[t] / sum_a;
            l1 += std::fabs(pa - pe);
            const float * ve = exact_v + static_cast<size_t>(t) * dim;
            const float * va = approx_v + static_cast<size_t>(t) * dim;
            for (uint32_t d = 0; d < dim; ++d) {
                out_exact[d] += pe * static_cast<double>(ve[d]);
                out_approx[d] += pa * static_cast<double>(va[d]);
            }
        }
        double norm_e_sq = 0.0;
        double diff_sq = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            const double diff = out_approx[d] - out_exact[d];
            norm_e_sq += out_exact[d] * out_exact[d];
            diff_sq += diff * diff;
        }
        const double denom = std::max(std::sqrt(norm_e_sq), 1e-12);
        const double rel = std::sqrt(diff_sq) / denom;
        if (!std::isfinite(rel) || !std::isfinite(l1)) {
            return make_outcome(KvRecomputeCode::NonFinite);
        }
        sum_rel += rel;
        if (rel > max_rel) {
            max_rel = rel;
        }
        sum_l1 += 0.5 * l1;
    }

    out.mean_rel_output_error = sum_rel / static_cast<double>(n_queries);
    out.max_rel_output_error = max_rel;
    out.mean_attention_l1 = sum_l1 / static_cast<double>(n_queries);
    return ok_outcome();
}

KvRecomputeOutcome apply_refresh_selection(
        const SyntheticKvFixture & fixture,
        const std::vector<uint32_t> & selected_token_pos,
        uint32_t budget_limit,
        std::vector<float> & out_approx_k,
        std::vector<float> & out_approx_v,
        uint32_t & out_refreshed) {
    out_refreshed = 0;
    KvRecomputeOutcome fixture_oc = verify_synthetic_fixture(fixture);
    if (!fixture_oc.ok()) {
        return fixture_oc;
    }
    if (budget_limit > kKvRecomputeHardMaxEntries) {
        return make_outcome(KvRecomputeCode::OverBudget);
    }
    if (selected_token_pos.size() > budget_limit) {
        return make_outcome(KvRecomputeCode::OverBudget);
    }
    const uint32_t n = fixture.config.num_tokens;
    const uint32_t dim = fixture.config.dim;
    const size_t cells = static_cast<size_t>(n) * dim;
    if (fixture.exact_k.size() != cells || fixture.exact_v.size() != cells ||
        fixture.approx_k.size() != cells || fixture.approx_v.size() != cells) {
        return make_outcome(KvRecomputeCode::InvalidArgument);
    }

    std::vector<uint8_t> seen(n, 0);
    for (uint32_t pos : selected_token_pos) {
        if (pos >= n) {
            return make_outcome(KvRecomputeCode::InvalidArgument);
        }
        if (seen[pos] != 0) {
            return make_outcome(KvRecomputeCode::DuplicateEntry);
        }
        seen[pos] = 1;
    }

    out_approx_k = fixture.approx_k;
    out_approx_v = fixture.approx_v;
    for (uint32_t pos : selected_token_pos) {
        const size_t base = static_cast<size_t>(pos) * dim;
        for (uint32_t d = 0; d < dim; ++d) {
            const float ek = fixture.exact_k[base + d];
            const float ev = fixture.exact_v[base + d];
            if (!std::isfinite(ek) || !std::isfinite(ev)) {
                return make_outcome(KvRecomputeCode::NonFinite);
            }
            out_approx_k[base + d] = ek;
            out_approx_v[base + d] = ev;
        }
    }
    out_refreshed = static_cast<uint32_t>(selected_token_pos.size());
    return ok_outcome();
}

// -----------------------------------------------------------------------------
// Synthetic controls / benchmark receipt
// -----------------------------------------------------------------------------

namespace {

KvRecomputeOutcome run_comparison(
        const SyntheticKvFixture & fixture,
        const std::string & label,
        const std::vector<uint32_t> & selected,
        uint32_t apply_budget,
        uint32_t reported_budget,
        bool within_budget,
        SyntheticComparison & out) {
    out = SyntheticComparison{};
    out.label = label;
    out.budget_limit = reported_budget;

    std::vector<float> ak;
    std::vector<float> av;
    uint32_t refreshed = 0;
    KvRecomputeOutcome oc = apply_refresh_selection(
            fixture, selected, apply_budget, ak, av, refreshed);
    out.outcome = oc;
    if (!oc.ok()) {
        return oc;
    }
    out.refreshed_token_pos = selected;
    std::sort(out.refreshed_token_pos.begin(), out.refreshed_token_pos.end());
    out.refreshed_count = refreshed;
    out.refresh_cost_units =
            static_cast<double>(refreshed) * fixture.config.refresh_cost_units;
    out.within_budget = within_budget && (refreshed <= reported_budget);

    oc = evaluate_attention_proxy(
            fixture.exact_k.data(),
            fixture.exact_v.data(),
            ak.data(),
            av.data(),
            fixture.queries.data(),
            fixture.config.num_tokens,
            fixture.config.dim,
            fixture.config.num_queries,
            out.quality);
    out.outcome = oc;
    return oc;
}

KvRecomputeOutcome fail_benchmark(
        SyntheticBenchmarkReceipt & out,
        const KvRecomputeOutcome & oc,
        const RefreshPlan & plan) {
    out.outcome = oc;
    out.selective_plan = plan;
    if (out.selective_plan.plan_sha256.empty()) {
        out.selective_plan.plan_sha256 = compute_plan_sha256(out.selective_plan);
    }
    out.receipt_sha256 = compute_benchmark_receipt_sha256(out);
    return out.outcome;
}

} // namespace

std::string compute_benchmark_receipt_sha256(const SyntheticBenchmarkReceipt & receipt) {
    std::string bytes;
    append_string(bytes, std::string("KVRB-v1"));
    append_u32(bytes, kKvRecomputeVersion);
    append_i32(bytes, static_cast<int32_t>(receipt.outcome.code));
    append_string(bytes, receipt.outcome.reason);
    append_config(bytes, receipt.config);
    append_comparison(bytes, receipt.no_refresh);
    append_comparison(bytes, receipt.random_refresh);
    append_comparison(bytes, receipt.selective_refresh);
    append_comparison(bytes, receipt.full_recompute);
    append_string(bytes, receipt.selective_plan.plan_sha256);
    append_bool(bytes, receipt.selective_improves_over_no_refresh);
    append_bool(bytes, receipt.selective_improves_over_random);
    append_bool(bytes, receipt.full_recompute_improves_over_selective);
    append_bool(bytes, receipt.full_recompute_within_budget);
    append_bool(bytes, receipt.selective_within_budget);
    append_bool(bytes, receipt.pinned_anchors_retained);
    append_bool(bytes, receipt.diversity_caps_respected);
    append_bool(bytes, receipt.budgets_and_caps_enforced);
    return sha256_hex_string(bytes);
}

KvRecomputeOutcome run_synthetic_benchmark(
        const SyntheticKvConfig & cfg,
        SyntheticBenchmarkReceipt & out) {
    out = SyntheticBenchmarkReceipt{};
    out.config = cfg;

    SyntheticKvFixture fixture;
    KvRecomputeOutcome fixture_oc = build_synthetic_kv_fixture(cfg, fixture);
    if (!fixture_oc.ok()) {
        RefreshPlan plan;
        plan.outcome = fixture_oc;
        plan.budget_limit = cfg.refresh_budget;
        plan.plan_sha256 = compute_plan_sha256(plan);
        return fail_benchmark(out, fixture_oc, plan);
    }

    KvRecomputeConfig rc;
    rc.max_refresh_entries = cfg.refresh_budget;
    rc.max_per_group = cfg.max_per_group;
    rc.cooldown_steps = cfg.cooldown_steps;

    RefreshPlan plan = plan_kv_refresh(fixture.entries, rc);
    if (!plan.outcome.ok()) {
        return fail_benchmark(out, plan.outcome, plan);
    }
    out.selective_plan = plan;

    std::vector<uint32_t> empty;
    KvRecomputeOutcome oc = run_comparison(
            fixture, "no-refresh", empty, cfg.refresh_budget, cfg.refresh_budget,
            true, out.no_refresh);
    if (!oc.ok()) {
        return fail_benchmark(out, oc, plan);
    }

    std::vector<uint32_t> random_selected =
            random_refresh_selection(cfg.num_tokens, cfg.refresh_budget, cfg.seed);
    oc = run_comparison(
            fixture, "random-refresh", random_selected,
            cfg.refresh_budget, cfg.refresh_budget, true, out.random_refresh);
    if (!oc.ok()) {
        return fail_benchmark(out, oc, plan);
    }

    oc = run_comparison(
            fixture, "selective-refresh", plan.selected_token_pos,
            cfg.refresh_budget, cfg.refresh_budget, true, out.selective_refresh);
    if (!oc.ok()) {
        return fail_benchmark(out, oc, plan);
    }

    std::vector<uint32_t> all_positions(cfg.num_tokens);
    for (uint32_t i = 0; i < cfg.num_tokens; ++i) {
        all_positions[i] = i;
    }
    const bool full_within = cfg.num_tokens <= cfg.refresh_budget;
    oc = run_comparison(
            fixture, "full-recompute", all_positions,
            cfg.num_tokens, cfg.refresh_budget, full_within, out.full_recompute);
    if (!oc.ok()) {
        return fail_benchmark(out, oc, plan);
    }

    out.selective_improves_over_no_refresh =
            out.selective_refresh.quality.mean_rel_output_error <
            out.no_refresh.quality.mean_rel_output_error;
    out.selective_improves_over_random =
            out.selective_refresh.quality.mean_rel_output_error <
            out.random_refresh.quality.mean_rel_output_error;
    out.full_recompute_improves_over_selective =
            out.full_recompute.quality.mean_rel_output_error <
            out.selective_refresh.quality.mean_rel_output_error;
    out.full_recompute_within_budget = out.full_recompute.within_budget;
    out.selective_within_budget =
            out.selective_refresh.within_budget &&
            plan.budget_used == out.selective_refresh.refreshed_count &&
            plan.budget_used <= cfg.refresh_budget;

    std::unordered_set<uint32_t> selected_set;
    for (uint32_t pos : out.selective_refresh.refreshed_token_pos) {
        selected_set.insert(pos);
    }
    bool pinned_ok = true;
    bool diversity_ok = true;
    std::unordered_map<uint32_t, uint32_t> group_counts;
    for (const CompressedKvEntry & e : fixture.entries) {
        if (e.pinned && selected_set.find(e.token_pos) == selected_set.end()) {
            pinned_ok = false;
        }
    }
    if (cfg.max_per_group > 0) {
        for (uint32_t idx : plan.selected_indices) {
            if (idx >= fixture.entries.size()) {
                diversity_ok = false;
                break;
            }
            const CompressedKvEntry & e = fixture.entries[idx];
            if (e.pinned) {
                continue;
            }
            uint32_t & used = group_counts[e.diversity_group];
            ++used;
            if (used > cfg.max_per_group) {
                diversity_ok = false;
                break;
            }
        }
    }
    out.pinned_anchors_retained = pinned_ok;
    out.diversity_caps_respected = diversity_ok;

    const bool budget_ok =
            out.no_refresh.within_budget &&
            out.random_refresh.within_budget &&
            out.selective_refresh.within_budget &&
            out.no_refresh.refreshed_count == 0 &&
            out.random_refresh.refreshed_count <= cfg.refresh_budget &&
            out.selective_refresh.refreshed_count <= cfg.refresh_budget &&
            plan.outcome.ok() &&
            plan.budget_used == out.selective_refresh.refreshed_count &&
            plan.budget_used <= cfg.refresh_budget;
    out.budgets_and_caps_enforced = budget_ok && pinned_ok && diversity_ok;

    out.outcome = ok_outcome();
    out.receipt_sha256 = compute_benchmark_receipt_sha256(out);
    return out.outcome;
}

KvRecomputeOutcome verify_benchmark_receipt(const SyntheticBenchmarkReceipt & receipt) {
    const std::string expected = compute_benchmark_receipt_sha256(receipt);
    if (expected != receipt.receipt_sha256) {
        return make_outcome(KvRecomputeCode::Tamper);
    }
    KvRecomputeOutcome plan_oc = verify_plan_receipt(receipt.selective_plan);
    if (!plan_oc.ok()) {
        return make_outcome(KvRecomputeCode::Tamper);
    }
    return ok_outcome();
}

} // namespace kv_recompute
} // namespace cyber_llama
