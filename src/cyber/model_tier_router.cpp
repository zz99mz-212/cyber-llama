// Clean-room deterministic model-tier / difficulty router prototype (R151).
// Classical CPU scalar arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/model_tier_router.hpp for the contract.

#include "cyber_llama/model_tier_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace tier_router {

// Defined below; declared here so the file-local receipt helper can call it.
static std::string canonical_decision_body(const RouteDecision & decision);

namespace {

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex ---------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const void * data, size_t len) {
        if (data == nullptr || len == 0u) {
            return;
        }
        const uint8_t * bytes = static_cast<const uint8_t *>(data);
        total_bytes_ += static_cast<uint64_t>(len);
        while (len > 0u) {
            const size_t room = 64u - buffered_;
            const size_t take = len < room ? len : room;
            std::memcpy(buffer_ + buffered_, bytes, take);
            buffered_ += take;
            bytes += take;
            len -= take;
            if (buffered_ == 64u) {
                transform(buffer_);
                buffered_ = 0u;
            }
        }
    }

    std::string hex_final() {
        const uint64_t bit_len = total_bytes_ * 8u;
        buffer_[buffered_++] = 0x80u;
        if (buffered_ > 56u) {
            while (buffered_ < 64u) {
                buffer_[buffered_++] = 0u;
            }
            transform(buffer_);
            buffered_ = 0u;
        }
        while (buffered_ < 56u) {
            buffer_[buffered_++] = 0u;
        }
        for (int i = 7; i >= 0; --i) {
            buffer_[buffered_++] = static_cast<uint8_t>((bit_len >> (8u * static_cast<unsigned>(i))) & 0xffu);
        }
        transform(buffer_);

        static const char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64u);
        for (uint32_t word : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(kHex[(word >> static_cast<unsigned>(shift)) & 0xfu]);
            }
        }
        return out;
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
        total_bytes_ = 0u;
        buffered_ = 0u;
    }

    void transform(const uint8_t block[64]) {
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
        for (size_t i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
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
        for (size_t i = 0u; i < 64u; ++i) {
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
    size_t buffered_;
    uint8_t buffer_[64];
};

bool is_finite(double value) noexcept {
    return std::isfinite(value);
}

bool in_unit(double value) noexcept {
    return is_finite(value) && value >= 0.0 && value <= 1.0;
}

double clamp01(double value) noexcept {
    if (!is_finite(value)) {
        return 0.0;
    }
    if (value < 0.0) {
        return 0.0;
    }
    if (value > 1.0) {
        return 1.0;
    }
    return value;
}

uint32_t tier_rank(Tier tier) noexcept {
    return static_cast<uint32_t>(tier);
}

bool valid_tier(Tier tier) noexcept {
    return tier_rank(tier) <= tier_rank(Tier::Large);
}

// Deterministic fixed-point rendering for canonical strings: six decimals,
// integer math only (no locale-dependent formatting of the fraction).
std::string fixed6(double value) {
    if (!is_finite(value)) {
        return "NODATA";
    }
    const bool negative = value < 0.0;
    const double magnitude = std::fabs(value);
    // Keep llround in range even for hostile-but-finite inputs (validation
    // rejects them, but canonicalization runs before validation).
    if (magnitude > 9.0e12) {
        return negative ? "-OVF" : "OVF";
    }
    const unsigned long long scaled =
            static_cast<unsigned long long>(std::llround(magnitude * 1000000.0));
    const unsigned long long whole = scaled / 1000000ull;
    const unsigned long long frac = scaled % 1000000ull;
    char frac_buffer[8];
    std::snprintf(frac_buffer, sizeof(frac_buffer), "%06llu", frac);
    std::string out;
    if (negative) {
        out.push_back('-');
    }
    out += std::to_string(whole);
    out.push_back('.');
    out += frac_buffer;
    return out;
}

std::string unit6(double value) {
    return fixed6(clamp01(value));
}

std::string flag(bool value) {
    return value ? "1" : "0";
}

std::string json_escape(const std::string & text) {
    std::string out;
    out.reserve(text.size() + 2u);
    for (char raw : text) {
        const unsigned char c = static_cast<unsigned char>(raw);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(c));
                    out += buffer;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string json_string(const std::string & text) {
    return "\"" + json_escape(text) + "\"";
}

std::string join_tokens(const std::vector<std::string> & tokens) {
    std::string out;
    for (size_t i = 0u; i < tokens.size(); ++i) {
        if (i != 0u) {
            out.push_back(',');
        }
        out += tokens[i];
    }
    return out;
}

std::string canonical_task(const RouteRequest & request) {
    const TaskFeatures & task = request.task;
    const RouteConstraints & limits = request.constraints;
    std::string out;
    out += "v=1";
    out += ";request=" + std::to_string(request.request_id);
    out += ";tokens=" + std::to_string(task.prompt_tokens);
    out += ";structure=" + unit6(task.structure_complexity);
    out += ";hops=" + std::to_string(task.multi_hop_hops);
    out += ";tools=" + flag(task.requires_tools);
    out += ";web=" + flag(task.requires_web);
    out += ";ambiguity=" + unit6(task.reasoning_ambiguity);
    out += ";uncertainty=" + unit6(task.uncertainty);
    out += ";verifier=";
    out += task.verifier_signal_present ? unit6(task.verifier_confidence) : "NODATA";
    out += ";budget=" + std::to_string(static_cast<uint32_t>(task.budget));
    out += ";latency=" + std::to_string(static_cast<uint32_t>(task.latency));
    out += ";ctx=" + std::to_string(limits.required_context_tokens);
    out += ";vram=" + std::to_string(limits.vram_budget_mb);
    out += ";quiet=" + flag(limits.quiet_hours_active);
    out += ";latency_budget=" + fixed6(limits.latency_budget_ms);
    out += ";cost_budget=" + fixed6(limits.cost_budget_units);
    out += ";min_quality=" + unit6(limits.min_quality);
    return out;
}

std::string canonical_config(const RouterConfig & cfg) {
    std::string out;
    out += "v=1";
    out += ";policy=" + std::to_string(static_cast<uint32_t>(cfg.policy));
    out += ";small=" + unit6(cfg.small_threshold);
    out += ";large=" + unit6(cfg.large_threshold);
    out += ";w_length=" + fixed6(cfg.length_weight);
    out += ";w_structure=" + fixed6(cfg.structure_weight);
    out += ";w_hop=" + fixed6(cfg.hop_weight);
    out += ";w_tool=" + fixed6(cfg.tool_weight);
    out += ";w_ambiguity=" + fixed6(cfg.ambiguity_weight);
    out += ";w_uncertainty=" + fixed6(cfg.uncertainty_weight);
    out += ";w_verifier=" + fixed6(cfg.verifier_weight);
    out += ";min_confidence=" + unit6(cfg.min_confidence);
    out += ";ambiguity_margin=" + unit6(cfg.ambiguity_margin);
    out += ";abstain_ambiguous=" + flag(cfg.abstain_on_ambiguous);
    out += ";require_verifier=" + flag(cfg.require_verifier_signal);
    out += ";max_hop_budget=" + std::to_string(cfg.max_hop_budget);
    return out;
}

std::string canonical_models(const std::vector<ModelCapability> & models) {
    std::string out;
    out += "v=1;count=" + std::to_string(models.size());
    for (const ModelCapability & model : models) {
        out += "|id=" + model.id;
        out += ",tier=" + std::to_string(tier_rank(model.tier));
        out += ",ctx=" + std::to_string(model.context_length);
        out += ",vram=" + std::to_string(model.vram_mb);
        out += ",cost=" + fixed6(model.cost_per_1k_tokens);
        out += ",tps=" + fixed6(model.tokens_per_sec);
        out += ",fixed_ms=" + fixed6(model.fixed_latency_ms);
        out += ",hops=" + std::to_string(model.max_hops);
        out += ",quality=" + unit6(model.quality_score);
        out += ",tools=" + flag(model.supports_tools);
        out += ",web=" + flag(model.supports_web);
        out += ",quiet=" + flag(model.quiet_hours_safe);
        out += ",static=" + std::to_string(model.static_rank);
        out += ",enabled=" + flag(model.enabled);
    }
    return out;
}

uint32_t evidence_count(const TaskFeatures & task) noexcept {
    uint32_t count = 0u;
    if (task.prompt_tokens > 0u) {
        ++count;
    }
    if (task.structure_complexity > 0.0) {
        ++count;
    }
    if (task.multi_hop_hops > 0u) {
        ++count;
    }
    if (task.requires_tools || task.requires_web) {
        ++count;
    }
    if (task.reasoning_ambiguity > 0.0) {
        ++count;
    }
    if (task.uncertainty > 0.0) {
        ++count;
    }
    if (task.verifier_signal_present) {
        ++count;
    }
    return count;
}

uint32_t hop_budget_for(const TaskFeatures & task, const RouterConfig & cfg) noexcept {
    uint64_t budget = task.multi_hop_hops;
    if (task.requires_tools) {
        ++budget;
    }
    if (task.requires_web) {
        ++budget;
    }
    if (task.reasoning_ambiguity > 0.5) {
        ++budget;
    }
    if (budget == 0u) {
        budget = 1u;
    }
    const uint64_t cap = cfg.max_hop_budget;
    if (budget > cap) {
        budget = cap;
    }
    return static_cast<uint32_t>(budget);
}

// log2(1 + tokens/128), normalized to [0, 1] with a 6-bit saturation point.
double length_term(uint32_t prompt_tokens) noexcept {
    const double scaled = std::log2(1.0 + static_cast<double>(prompt_tokens) / 128.0) / 6.0;
    return clamp01(scaled);
}

double hop_term(uint32_t hops) noexcept {
    return clamp01(static_cast<double>(hops) / 8.0);
}

double tool_term(const TaskFeatures & task) noexcept {
    double value = 0.0;
    if (task.requires_tools) {
        value += 0.5;
    }
    if (task.requires_web) {
        value += 0.5;
    }
    return clamp01(value);
}

Tier tier_for(double score, const RouterConfig & cfg) noexcept {
    if (score < cfg.small_threshold) {
        return Tier::Small;
    }
    if (score < cfg.large_threshold) {
        return Tier::Medium;
    }
    return Tier::Large;
}

double normalized_margin(double score, const RouterConfig & cfg) noexcept {
    const double nearest = std::min(std::fabs(score - cfg.small_threshold),
                                    std::fabs(score - cfg.large_threshold));
    const double upper_gap = std::max(1.0 - cfg.large_threshold, 1e-9);
    const double gap = std::min(std::min(cfg.small_threshold,
                                        cfg.large_threshold - cfg.small_threshold),
                                upper_gap);
    if (!(gap > 0.0)) {
        return 0.0;
    }
    return clamp01(nearest / gap);
}

double confidence_for(double margin, uint32_t evidence, const TaskFeatures & task) noexcept {
    double value = 0.55 + 0.45 * clamp01(margin);
    value -= 0.15 * std::max(task.reasoning_ambiguity, task.uncertainty);
    if (task.verifier_signal_present) {
        value -= 0.10 * (1.0 - clamp01(task.verifier_confidence));
    }
    const double evidence_factor = std::min(1.0, 0.5 + 0.125 * static_cast<double>(evidence));
    return clamp01(value * evidence_factor);
}

double estimated_latency_ms(const ModelCapability & model, uint32_t prompt_tokens) noexcept {
    return model.fixed_latency_ms +
           (static_cast<double>(prompt_tokens) / model.tokens_per_sec) * 1000.0;
}

double estimated_cost(const ModelCapability & model, uint32_t prompt_tokens) noexcept {
    return (static_cast<double>(prompt_tokens) / 1000.0) * model.cost_per_1k_tokens;
}

void reject(std::string * reason, const char * token) {
    if (reason != nullptr) {
        *reason = token;
    }
}

RouteStatus difficulty_finish(DifficultyEstimate & estimate, RouteStatus status) {
    estimate.status = status;
    estimate.reason = status_reason(status);
    estimate.abstain = (status == RouteStatus::NoEvidence ||
                        status == RouteStatus::MissingVerifier ||
                        status == RouteStatus::AmbiguousEvidence ||
                        status == RouteStatus::LowConfidence);
    return status;
}

RouteStatus decision_finish(RouteDecision & decision, RouteStatus status, bool abstain) {
    decision.status = status;
    decision.reason = status_reason(status);
    decision.abstain = abstain;
    decision.decision_sha256.clear();
    std::string body = canonical_decision_body(decision);
    decision.decision_sha256 = sha256_hex(body);
    return status;
}

// True when every field of `a` sorts before `b` under the given policy.
bool model_less(RoutePolicy policy, BudgetClass budget, LatencyClass latency,
                const ModelCapability & a, const ModelCapability & b,
                uint32_t prompt_tokens) {
    auto tie = [&a, &b]() { return a.id < b.id; };
    switch (policy) {
        case RoutePolicy::Difficulty: {
            if (tier_rank(a.tier) != tier_rank(b.tier)) {
                return tier_rank(a.tier) < tier_rank(b.tier);
            }
            if (budget == BudgetClass::Tight &&
                a.cost_per_1k_tokens != b.cost_per_1k_tokens) {
                return a.cost_per_1k_tokens < b.cost_per_1k_tokens;
            }
            if (latency == LatencyClass::Interactive) {
                const double la = estimated_latency_ms(a, prompt_tokens);
                const double lb = estimated_latency_ms(b, prompt_tokens);
                if (la != lb) {
                    return la < lb;
                }
            }
            if (a.cost_per_1k_tokens != b.cost_per_1k_tokens) {
                return a.cost_per_1k_tokens < b.cost_per_1k_tokens;
            }
            const double la = estimated_latency_ms(a, prompt_tokens);
            const double lb = estimated_latency_ms(b, prompt_tokens);
            if (la != lb) {
                return la < lb;
            }
            return tie();
        }
        case RoutePolicy::FixedSmall:
            if (tier_rank(a.tier) != tier_rank(b.tier)) {
                return tier_rank(a.tier) < tier_rank(b.tier);
            }
            return tie();
        case RoutePolicy::FixedLarge:
            if (tier_rank(a.tier) != tier_rank(b.tier)) {
                return tier_rank(a.tier) > tier_rank(b.tier);
            }
            return tie();
        case RoutePolicy::StaticTier:
            if (a.static_rank != b.static_rank) {
                return a.static_rank < b.static_rank;
            }
            return tie();
    }
    return tie();
}

RouteStatus constraint_status(const TaskFeatures & task,
                              const RouteConstraints & limits,
                              const ModelCapability & model) noexcept {
    if (limits.required_context_tokens > 0u &&
        model.context_length < limits.required_context_tokens) {
        return RouteStatus::ContextInfeasible;
    }
    if ((task.requires_tools && !model.supports_tools) ||
        (task.requires_web && !model.supports_web) ||
        (task.multi_hop_hops > model.max_hops) ||
        (limits.min_quality > 0.0 && model.quality_score < limits.min_quality)) {
        return RouteStatus::CapabilityInfeasible;
    }
    if (limits.vram_budget_mb > 0u && model.vram_mb > limits.vram_budget_mb) {
        return RouteStatus::VramInfeasible;
    }
    if (limits.quiet_hours_active && !model.quiet_hours_safe) {
        return RouteStatus::QuietHoursInfeasible;
    }
    if (limits.latency_budget_ms > 0.0 &&
        estimated_latency_ms(model, task.prompt_tokens) > limits.latency_budget_ms) {
        return RouteStatus::LatencyInfeasible;
    }
    if (limits.cost_budget_units > 0.0 &&
        estimated_cost(model, task.prompt_tokens) > limits.cost_budget_units) {
        return RouteStatus::CostInfeasible;
    }
    return RouteStatus::Ok;
}

int constraint_priority(RouteStatus status) noexcept {
    switch (status) {
        case RouteStatus::ContextInfeasible: return 0;
        case RouteStatus::CapabilityInfeasible: return 1;
        case RouteStatus::VramInfeasible: return 2;
        case RouteStatus::QuietHoursInfeasible: return 3;
        case RouteStatus::LatencyInfeasible: return 4;
        case RouteStatus::CostInfeasible: return 5;
        default: return 6;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Public constants / names
// ---------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * claim_notice() noexcept {
    return "classical CPU deterministic policy prototype; no quantum algorithm, "
           "no quantum speedup claim, synthetic fixtures only";
}

std::string sha256_hex(const std::string & data) {
    return sha256_hex(data.data(), data.size());
}

std::string sha256_hex(const void * data, size_t len) {
    Sha256 hash;
    hash.update(data, len);
    return hash.hex_final();
}

const char * status_reason(RouteStatus status) noexcept {
    switch (status) {
        case RouteStatus::Ok: return "OK";
        case RouteStatus::InvalidArgument: return "RED:invalid-argument";
        case RouteStatus::InvalidConfig: return "RED:invalid-config";
        case RouteStatus::InvalidTask: return "RED:invalid-task";
        case RouteStatus::NoModels: return "NODATA:no-models";
        case RouteStatus::MalformedModel: return "RED:malformed-model";
        case RouteStatus::DuplicateModelId: return "RED:duplicate-model-id";
        case RouteStatus::NoEvidence: return "NODATA:no-evidence";
        case RouteStatus::MissingVerifier: return "NODATA:missing-verifier";
        case RouteStatus::AmbiguousEvidence: return "NODATA:ambiguous-evidence";
        case RouteStatus::LowConfidence: return "NODATA:low-confidence";
        case RouteStatus::TierUnavailable: return "NODATA:no-model-meets-tier";
        case RouteStatus::ContextInfeasible: return "NODATA:context-infeasible";
        case RouteStatus::CapabilityInfeasible: return "NODATA:capability-infeasible";
        case RouteStatus::VramInfeasible: return "NODATA:vram-infeasible";
        case RouteStatus::QuietHoursInfeasible: return "NODATA:quiet-hours-infeasible";
        case RouteStatus::LatencyInfeasible: return "NODATA:latency-infeasible";
        case RouteStatus::CostInfeasible: return "NODATA:cost-infeasible";
        case RouteStatus::TamperDetected: return "RED:tamper-detected";
    }
    return "RED:unknown-status";
}

const char * tier_name(Tier tier) noexcept {
    switch (tier) {
        case Tier::Small: return "small";
        case Tier::Medium: return "medium";
        case Tier::Large: return "large";
    }
    return "unknown";
}

const char * policy_name(RoutePolicy policy) noexcept {
    switch (policy) {
        case RoutePolicy::Difficulty: return "difficulty";
        case RoutePolicy::FixedSmall: return "fixed-small";
        case RoutePolicy::FixedLarge: return "fixed-large";
        case RoutePolicy::StaticTier: return "static-tier";
    }
    return "unknown";
}

const char * budget_class_name(BudgetClass budget) noexcept {
    switch (budget) {
        case BudgetClass::Tight: return "tight";
        case BudgetClass::Normal: return "normal";
        case BudgetClass::Ample: return "ample";
    }
    return "unknown";
}

const char * latency_class_name(LatencyClass latency) noexcept {
    switch (latency) {
        case LatencyClass::Interactive: return "interactive";
        case LatencyClass::Batch: return "batch";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

RouteStatus validate_config(const RouterConfig & cfg, std::string * reason) noexcept {
    if (!in_unit(cfg.small_threshold) || !in_unit(cfg.large_threshold) ||
        !(cfg.small_threshold < cfg.large_threshold)) {
        reject(reason, "RED:invalid-config:thresholds");
        return RouteStatus::InvalidConfig;
    }
    const double weights[] = {
        cfg.length_weight, cfg.structure_weight, cfg.hop_weight, cfg.tool_weight,
        cfg.ambiguity_weight, cfg.uncertainty_weight, cfg.verifier_weight,
    };
    double weight_sum = 0.0;
    for (double weight : weights) {
        if (!is_finite(weight) || weight < 0.0 || weight > kHardMaxWeight) {
            reject(reason, "RED:invalid-config:weights");
            return RouteStatus::InvalidConfig;
        }
        weight_sum += weight;
    }
    if (!(weight_sum > 0.0)) {
        reject(reason, "RED:invalid-config:zero-weights");
        return RouteStatus::InvalidConfig;
    }
    if (!in_unit(cfg.min_confidence)) {
        reject(reason, "RED:invalid-config:min-confidence");
        return RouteStatus::InvalidConfig;
    }
    if (!is_finite(cfg.ambiguity_margin) || cfg.ambiguity_margin < 0.0 ||
        cfg.ambiguity_margin > 0.5) {
        reject(reason, "RED:invalid-config:ambiguity-margin");
        return RouteStatus::InvalidConfig;
    }
    if (cfg.max_hop_budget < 1u || cfg.max_hop_budget > kHardMaxHops) {
        reject(reason, "RED:invalid-config:max-hop-budget");
        return RouteStatus::InvalidConfig;
    }
    if (static_cast<uint32_t>(cfg.policy) > static_cast<uint32_t>(RoutePolicy::StaticTier)) {
        reject(reason, "RED:invalid-config:policy");
        return RouteStatus::InvalidConfig;
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return RouteStatus::Ok;
}

RouteStatus validate_task(const TaskFeatures & task, std::string * reason) noexcept {
    if (task.prompt_tokens > kHardMaxPromptTokens) {
        reject(reason, "RED:invalid-task:prompt-tokens");
        return RouteStatus::InvalidTask;
    }
    if (!in_unit(task.structure_complexity) ||
        !in_unit(task.reasoning_ambiguity) ||
        !in_unit(task.uncertainty) ||
        (task.verifier_signal_present && !in_unit(task.verifier_confidence))) {
        reject(reason, "RED:invalid-task:feature-range");
        return RouteStatus::InvalidTask;
    }
    if (task.multi_hop_hops > kHardMaxHops) {
        reject(reason, "RED:invalid-task:hops");
        return RouteStatus::InvalidTask;
    }
    if (static_cast<uint32_t>(task.budget) > static_cast<uint32_t>(BudgetClass::Ample) ||
        static_cast<uint32_t>(task.latency) > static_cast<uint32_t>(LatencyClass::Batch)) {
        reject(reason, "RED:invalid-task:class");
        return RouteStatus::InvalidTask;
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return RouteStatus::Ok;
}

RouteStatus validate_constraints(const RouteConstraints & limits, std::string * reason) noexcept {
    if (limits.required_context_tokens > kHardMaxContextTokens) {
        reject(reason, "RED:invalid-constraints:context");
        return RouteStatus::InvalidArgument;
    }
    if (!is_finite(limits.latency_budget_ms) || limits.latency_budget_ms < 0.0 ||
        limits.latency_budget_ms > 1.0e12 ||
        !is_finite(limits.cost_budget_units) || limits.cost_budget_units < 0.0 ||
        limits.cost_budget_units > 1.0e12 ||
        !in_unit(limits.min_quality)) {
        reject(reason, "RED:invalid-constraints:limit");
        return RouteStatus::InvalidArgument;
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return RouteStatus::Ok;
}

RouteStatus validate_models(const std::vector<ModelCapability> & models,
                            std::string * reason) noexcept {
    if (models.size() > kHardMaxModels) {
        reject(reason, "RED:malformed-model:too-many");
        return RouteStatus::InvalidArgument;
    }
    for (size_t i = 0u; i < models.size(); ++i) {
        const ModelCapability & model = models[i];
        if (model.id.empty() || model.id.size() > kHardMaxModelIdLength) {
            reject(reason, "RED:malformed-model:id");
            return RouteStatus::MalformedModel;
        }
        for (size_t j = 0u; j < i; ++j) {
            if (models[j].id == model.id) {
                reject(reason, "RED:duplicate-model-id");
                return RouteStatus::DuplicateModelId;
            }
        }
        if (!valid_tier(model.tier) || model.context_length == 0u ||
            model.context_length > kHardMaxContextTokens || model.vram_mb == 0u ||
            model.max_hops > kHardMaxHops || !in_unit(model.quality_score) ||
            !is_finite(model.cost_per_1k_tokens) || model.cost_per_1k_tokens < 0.0 ||
            model.cost_per_1k_tokens > 1.0e9 ||
            !is_finite(model.tokens_per_sec) || !(model.tokens_per_sec > 0.0) ||
            model.tokens_per_sec > 1.0e9 ||
            !is_finite(model.fixed_latency_ms) || model.fixed_latency_ms < 0.0 ||
            model.fixed_latency_ms > 1.0e9) {
            reject(reason, "RED:malformed-model:fields");
            return RouteStatus::MalformedModel;
        }
    }
    if (reason != nullptr) {
        reason->clear();
    }
    return RouteStatus::Ok;
}

// ---------------------------------------------------------------------------
// Difficulty
// ---------------------------------------------------------------------------

RouteStatus estimate_difficulty(const TaskFeatures & task,
                                const RouterConfig & cfg,
                                DifficultyEstimate & out) {
    out = DifficultyEstimate{};
    std::string reason;
    RouteStatus status = validate_config(cfg, &reason);
    if (status != RouteStatus::Ok) {
        return difficulty_finish(out, status);
    }
    status = validate_task(task, &reason);
    if (status != RouteStatus::Ok) {
        return difficulty_finish(out, status);
    }

    out.evidence_count = evidence_count(task);
    out.hop_budget = hop_budget_for(task, cfg);

    if (out.evidence_count == 0u) {
        out.missing.push_back("NODATA:no-evidence");
        return difficulty_finish(out, RouteStatus::NoEvidence);
    }
    if (cfg.require_verifier_signal && !task.verifier_signal_present) {
        out.missing.push_back("NODATA:missing-verifier");
        return difficulty_finish(out, RouteStatus::MissingVerifier);
    }

    double weight_sum = 0.0;
    double weighted = 0.0;
    auto add = [&](const char * name, double raw, double weight) {
        if (!(weight > 0.0)) {
            return;
        }
        FeatureContribution contribution;
        contribution.name = name;
        contribution.raw = clamp01(raw);
        contribution.weight = weight;
        weight_sum += weight;
        weighted += weight * contribution.raw;
        out.contributions.push_back(contribution);
    };

    add("length", length_term(task.prompt_tokens), cfg.length_weight);
    add("structure", task.structure_complexity, cfg.structure_weight);
    add("hops", hop_term(task.multi_hop_hops), cfg.hop_weight);
    add("tools", tool_term(task), cfg.tool_weight);
    add("ambiguity", task.reasoning_ambiguity, cfg.ambiguity_weight);
    add("uncertainty", task.uncertainty, cfg.uncertainty_weight);
    if (task.verifier_signal_present) {
        add("verifier", 1.0 - task.verifier_confidence, cfg.verifier_weight);
    } else {
        out.missing.push_back("NODATA:missing-verifier");
    }

    if (!(weight_sum > 0.0)) {
        // Every active term was absent (for example only the verifier weight is
        // set but no verifier signal was supplied): refuse instead of guessing.
        out.missing.push_back("NODATA:no-active-terms");
        return difficulty_finish(out, RouteStatus::InvalidConfig);
    }

    out.score = clamp01(weighted / weight_sum);
    for (FeatureContribution & contribution : out.contributions) {
        contribution.contribution = contribution.weight * contribution.raw / weight_sum;
    }

    out.suggested_tier = tier_for(out.score, cfg);
    out.margin = normalized_margin(out.score, cfg);
    out.ambiguous = out.margin < cfg.ambiguity_margin &&
                    (task.reasoning_ambiguity > 0.5 || task.uncertainty > 0.5);
    out.confidence = confidence_for(out.margin, out.evidence_count, task);

    if (out.ambiguous && cfg.abstain_on_ambiguous) {
        return difficulty_finish(out, RouteStatus::AmbiguousEvidence);
    }
    if (out.confidence < cfg.min_confidence) {
        return difficulty_finish(out, RouteStatus::LowConfidence);
    }
    return difficulty_finish(out, RouteStatus::Ok);
}

// ---------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------

std::string canonical_decision_body(const RouteDecision & decision) {
    std::string out;
    out += "receipt=" + std::to_string(decision.receipt_version);
    out += ";class=" + decision.execution_class;
    out += ";status=" + std::to_string(static_cast<int32_t>(decision.status));
    out += ";reason=" + decision.reason;
    out += ";policy=" + std::to_string(static_cast<uint32_t>(decision.policy));
    out += ";request=" + std::to_string(decision.request_id);
    out += ";query=" + flag(decision.query_influenced);
    out += ";abstain=" + flag(decision.abstain);
    out += ";selected=" + (decision.selected_model_id.empty() ? "-" : decision.selected_model_id);
    out += ";tier=" + std::to_string(tier_rank(decision.selected_tier));
    out += ";hop_budget=" + std::to_string(decision.hop_budget);
    out += ";difficulty_status=" + std::to_string(static_cast<int32_t>(decision.difficulty.status));
    out += ";score=" + unit6(decision.difficulty.score);
    out += ";suggested_tier=" + std::to_string(tier_rank(decision.difficulty.suggested_tier));
    out += ";confidence=" + unit6(decision.difficulty.confidence);
    out += ";margin=" + unit6(decision.difficulty.margin);
    out += ";ambiguous=" + flag(decision.difficulty.ambiguous);
    out += ";evidence=" + std::to_string(decision.difficulty.evidence_count);
    out += ";missing=" + join_tokens(decision.difficulty.missing);
    for (const FeatureContribution & contribution : decision.difficulty.contributions) {
        out += ";contrib=" + contribution.name;
        out += "," + unit6(contribution.raw);
        out += "," + fixed6(contribution.weight);
        out += "," + unit6(contribution.contribution);
    }
    out += ";input=" + decision.input_sha256;
    out += ";config=" + decision.config_sha256;
    out += ";models=" + decision.models_sha256;
    for (const CandidateDecision & candidate : decision.candidates) {
        out += ";cand=" + candidate.model_id;
        out += "," + std::to_string(tier_rank(candidate.tier));
        out += "," + flag(candidate.feasible);
        out += "," + std::to_string(static_cast<int32_t>(candidate.reject_status));
        out += "," + candidate.reject_reason;
        out += "," + std::to_string(candidate.rank);
        out += "," + flag(candidate.selected);
    }
    return out;
}

bool verify_receipt(const RouteDecision & decision) {
    if (decision.decision_sha256.size() != 64u) {
        return false;
    }
    for (char c : decision.decision_sha256) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) {
            return false;
        }
    }
    return sha256_hex(canonical_decision_body(decision)) == decision.decision_sha256;
}

std::string canonical_receipt_json(const RouteDecision & decision) {
    std::string out;
    out += "{";
    out += "\"receipt_version\":" + std::to_string(decision.receipt_version);
    out += ",\"execution_class\":" + json_string(decision.execution_class);
    out += ",\"status\":" + std::to_string(static_cast<int32_t>(decision.status));
    out += ",\"reason\":" + json_string(decision.reason);
    out += ",\"policy\":" + std::to_string(static_cast<uint32_t>(decision.policy));
    out += ",\"policy_name\":" + json_string(policy_name(decision.policy));
    out += ",\"request_id\":" + std::to_string(decision.request_id);
    out += ",\"query_influenced\":";
    out += decision.query_influenced ? "true" : "false";
    out += ",\"abstain\":";
    out += decision.abstain ? "true" : "false";
    out += ",\"selected_model_id\":" + json_string(decision.selected_model_id);
    out += ",\"selected_tier\":" + std::to_string(tier_rank(decision.selected_tier));
    out += ",\"selected_tier_name\":" + json_string(tier_name(decision.selected_tier));
    out += ",\"hop_budget\":" + std::to_string(decision.hop_budget);

    out += ",\"difficulty\":{";
    out += "\"status\":" + std::to_string(static_cast<int32_t>(decision.difficulty.status));
    out += ",\"reason\":" + json_string(decision.difficulty.reason);
    out += ",\"score_micro\":" + fixed6(decision.difficulty.score);
    out += ",\"suggested_tier\":" + std::to_string(tier_rank(decision.difficulty.suggested_tier));
    out += ",\"suggested_tier_name\":" + json_string(tier_name(decision.difficulty.suggested_tier));
    out += ",\"confidence_micro\":" + fixed6(decision.difficulty.confidence);
    out += ",\"margin_micro\":" + fixed6(decision.difficulty.margin);
    out += ",\"ambiguous\":";
    out += decision.difficulty.ambiguous ? "true" : "false";
    out += ",\"abstain\":";
    out += decision.difficulty.abstain ? "true" : "false";
    out += ",\"evidence_count\":" + std::to_string(decision.difficulty.evidence_count);
    out += ",\"hop_budget\":" + std::to_string(decision.difficulty.hop_budget);
    out += ",\"missing\":[";
    for (size_t i = 0u; i < decision.difficulty.missing.size(); ++i) {
        if (i != 0u) {
            out += ",";
        }
        out += json_string(decision.difficulty.missing[i]);
    }
    out += "],\"contributions\":[";
    for (size_t i = 0u; i < decision.difficulty.contributions.size(); ++i) {
        const FeatureContribution & contribution = decision.difficulty.contributions[i];
        if (i != 0u) {
            out += ",";
        }
        out += "{\"name\":" + json_string(contribution.name);
        out += ",\"raw_micro\":" + fixed6(contribution.raw);
        out += ",\"weight_micro\":" + fixed6(contribution.weight);
        out += ",\"contribution_micro\":" + fixed6(contribution.contribution);
        out += "}";
    }
    out += "]}";

    out += ",\"candidates\":[";
    for (size_t i = 0u; i < decision.candidates.size(); ++i) {
        const CandidateDecision & candidate = decision.candidates[i];
        if (i != 0u) {
            out += ",";
        }
        out += "{\"model_id\":" + json_string(candidate.model_id);
        out += ",\"tier\":" + std::to_string(tier_rank(candidate.tier));
        out += ",\"feasible\":";
        out += candidate.feasible ? "true" : "false";
        out += ",\"reject_status\":" + std::to_string(static_cast<int32_t>(candidate.reject_status));
        out += ",\"reject_reason\":" + json_string(candidate.reject_reason);
        out += ",\"rank\":" + std::to_string(candidate.rank);
        out += ",\"selected\":";
        out += candidate.selected ? "true" : "false";
        out += "}";
    }
    out += "]";

    out += ",\"input_sha256\":" + json_string(decision.input_sha256);
    out += ",\"config_sha256\":" + json_string(decision.config_sha256);
    out += ",\"models_sha256\":" + json_string(decision.models_sha256);
    out += ",\"decision_sha256\":" + json_string(decision.decision_sha256);
    out += "}";
    return out;
}

// ---------------------------------------------------------------------------
// Route
// ---------------------------------------------------------------------------

RouteStatus route(const RouteRequest & request,
                  const std::vector<ModelCapability> & models,
                  const RouterConfig & cfg,
                  RouteDecision & out) {
    out = RouteDecision{};
    out.policy = cfg.policy;
    out.request_id = request.request_id;
    out.query_influenced = cfg.policy == RoutePolicy::Difficulty;
    out.input_sha256 = sha256_hex(canonical_task(request));
    out.config_sha256 = sha256_hex(canonical_config(cfg));
    out.models_sha256 = sha256_hex(canonical_models(models));

    std::string reason;
    RouteStatus status = validate_config(cfg, &reason);
    if (status != RouteStatus::Ok) {
        return decision_finish(out, status, false);
    }
    if (request.request_id == 0u) {
        return decision_finish(out, RouteStatus::InvalidArgument, false);
    }
    status = validate_task(request.task, &reason);
    if (status != RouteStatus::Ok) {
        return decision_finish(out, status, false);
    }
    status = validate_constraints(request.constraints, &reason);
    if (status != RouteStatus::Ok) {
        return decision_finish(out, status, false);
    }
    status = validate_models(models, &reason);
    if (status != RouteStatus::Ok) {
        return decision_finish(out, status, false);
    }

    DifficultyEstimate estimate;
    const RouteStatus estimate_status = estimate_difficulty(request.task, cfg, estimate);
    out.difficulty = estimate;
    out.hop_budget = estimate.hop_budget;

    const bool hard_refusal = estimate_status == RouteStatus::NoEvidence ||
                              estimate_status == RouteStatus::MissingVerifier ||
                              estimate_status == RouteStatus::InvalidTask ||
                              estimate_status == RouteStatus::InvalidConfig;
    const bool soft_refusal = estimate_status == RouteStatus::AmbiguousEvidence ||
                              estimate_status == RouteStatus::LowConfidence;
    if (hard_refusal || (soft_refusal && cfg.policy == RoutePolicy::Difficulty)) {
        return decision_finish(out, estimate_status, true);
    }

    bool any_enabled = false;
    for (const ModelCapability & model : models) {
        if (model.enabled) {
            any_enabled = true;
            break;
        }
    }
    if (!any_enabled) {
        return decision_finish(out, RouteStatus::NoModels, false);
    }

    std::vector<size_t> feasible;
    std::vector<size_t> candidate_index(models.size(), std::numeric_limits<size_t>::max());
    for (size_t i = 0u; i < models.size(); ++i) {
        const ModelCapability & model = models[i];
        if (!model.enabled) {
            continue;
        }
        CandidateDecision candidate;
        candidate.model_id = model.id;
        candidate.tier = model.tier;
        candidate.reject_status = constraint_status(request.task, request.constraints, model);
        candidate.feasible = candidate.reject_status == RouteStatus::Ok;
        candidate.reject_reason = status_reason(candidate.reject_status);
        candidate_index[i] = out.candidates.size();
        out.candidates.push_back(candidate);
        if (candidate.feasible) {
            feasible.push_back(i);
        }
    }

    if (feasible.empty()) {
        RouteStatus dominant = RouteStatus::CapabilityInfeasible;
        int best_priority = 1000;
        for (const CandidateDecision & candidate : out.candidates) {
            const int priority = constraint_priority(candidate.reject_status);
            if (priority < best_priority) {
                best_priority = priority;
                dominant = candidate.reject_status;
            }
        }
        return decision_finish(out, dominant, false);
    }

    std::sort(feasible.begin(), feasible.end(), [&](size_t a, size_t b) {
        return model_less(cfg.policy, request.task.budget, request.task.latency,
                          models[a], models[b], request.task.prompt_tokens);
    });

    size_t chosen = feasible.size();
    if (cfg.policy == RoutePolicy::Difficulty) {
        const uint32_t floor_rank = tier_rank(estimate.suggested_tier);
        for (size_t position = 0u; position < feasible.size(); ++position) {
            if (tier_rank(models[feasible[position]].tier) >= floor_rank) {
                chosen = position;
                break;
            }
        }
        if (chosen == feasible.size()) {
            return decision_finish(out, RouteStatus::TierUnavailable, false);
        }
    } else {
        chosen = 0u;
    }

    for (size_t position = 0u; position < feasible.size(); ++position) {
        CandidateDecision & candidate = out.candidates[candidate_index[feasible[position]]];
        candidate.rank = static_cast<uint32_t>(position + 1u);
        if (position == chosen) {
            candidate.selected = true;
        }
    }

    const ModelCapability & selected = models[feasible[chosen]];
    out.selected_model_id = selected.id;
    out.selected_tier = selected.tier;
    return decision_finish(out, RouteStatus::Ok, false);
}

} // namespace tier_router
} // namespace cyber_llama
