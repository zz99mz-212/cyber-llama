// Clean-room deterministic multi-model ensemble / aggregation prototype (R166).
// Classical CPU scalar arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/model_ensemble.hpp for the contract.

#include "cyber_llama/model_ensemble.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace cyber_llama {
namespace ensemble {

namespace {

// ---- basic validation helpers ----------------------------------------------

bool is_finite(double value) noexcept {
    return std::isfinite(value);
}

bool in_unit(double value) noexcept {
    return is_finite(value) && value >= 0.0 && value <= 1.0;
}

void reject(std::string * reason, const char * text) {
    if (reason != nullptr) {
        *reason = text;
    }
}

void clear_reason(std::string * reason) {
    if (reason != nullptr) {
        reason->clear();
    }
}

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
            buffer_[buffered_++] =
                static_cast<uint8_t>((bit_len >> (8u * static_cast<unsigned>(i))) & 0xffu);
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
            const uint32_t s0 =
                rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 =
                rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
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
    uint64_t total_bytes_ = 0u;
    uint8_t buffer_[64];
    size_t buffered_ = 0u;
};

// ---- canonical text helpers ------------------------------------------------

std::string flag(bool value) {
    return value ? "1" : "0";
}

std::string json_bool(bool value) {
    return value ? "true" : "false";
}

std::string json_string(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 2u);
    out.push_back('"');
    for (char ch : value) {
        const unsigned char c = static_cast<unsigned char>(ch);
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
                    static const char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4u) & 0xfu]);
                    out.push_back(kHex[c & 0xfu]);
                } else {
                    out.push_back(ch);
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

// Deterministic integer micro-units: avoids locale/formatting drift.
std::string fixed6(double value) {
    if (!std::isfinite(value)) {
        return "0";
    }
    const long long micro = static_cast<long long>(std::llround(value * 1e6));
    return std::to_string(micro);
}

template <typename Container>
std::string json_string_array(const Container & values) {
    std::string out = "[";
    bool first = true;
    for (const std::string & value : values) {
        if (!first) {
            out += ",";
        }
        first = false;
        out += json_string(value);
    }
    out += "]";
    return out;
}

// ---- canonical hashes ------------------------------------------------------

std::string canonical_request(const EnsembleRequest & request) {
    std::string out;
    out += "request=" + std::to_string(request.request_id);
    out += ";query=" + json_string(request.query);
    for (const AnswerCandidate & candidate : request.candidates) {
        out += ";cand=" + json_string(candidate.member_id);
        out += "," + json_string(candidate.answer);
        out += "," + json_string(candidate.evidence);
        out += "," + fixed6(candidate.confidence);
        out += "," + flag(candidate.verifier_passed);
        out += "," + fixed6(candidate.verifier_score);
        out += "," + flag(candidate.out_of_distribution);
        out += "," + json_string_array(candidate.citations);
    }
    return out;
}

std::string canonical_members(const std::vector<MemberSpec> & members) {
    std::string out;
    for (const MemberSpec & member : members) {
        out += ";member=" + json_string(member.id);
        out += "," + json_string(member.capability);
        out += "," + std::to_string(member.vram_mb);
        out += "," + fixed6(member.cost_units);
        out += "," + fixed6(member.latency_ms);
        out += "," + fixed6(member.base_confidence);
        out += "," + fixed6(member.calibration);
        out += "," + std::to_string(static_cast<uint32_t>(member.rights));
        out += "," + std::to_string(member.context_tokens);
        out += "," + flag(member.enabled);
    }
    return out;
}

std::string canonical_config(const EnsembleConfig & cfg) {
    std::string out;
    out += "policy=" + std::to_string(static_cast<uint32_t>(cfg.policy));
    out += ";min_agreement=" + fixed6(cfg.min_agreement);
    out += ";min_confidence=" + fixed6(cfg.min_confidence);
    out += ";abstain_on_tie=" + flag(cfg.abstain_on_tie);
    out += ";abstain_on_disagreement=" + flag(cfg.abstain_on_disagreement);
    out += ";require_verifier=" + flag(cfg.require_verifier);
    out += ";confidence_weight=" + fixed6(cfg.confidence_weight);
    out += ";calibration_weight=" + fixed6(cfg.calibration_weight);
    out += ";verifier_weight=" + fixed6(cfg.verifier_weight);
    out += ";cost_weight=" + fixed6(cfg.cost_weight);
    out += ";vram_budget=" + std::to_string(cfg.vram_budget_mb);
    out += ";cost_budget=" + fixed6(cfg.cost_budget_units);
    out += ";time_budget=" + fixed6(cfg.time_budget_ms);
    out += ";required_context=" + std::to_string(cfg.required_context_tokens);
    out += ";required_capability=" + json_string(cfg.required_capability);
    out += ";max_members=" + std::to_string(cfg.max_members);
    return out;
}

void append_decision_fields(std::string & out, const EnsembleDecision & decision) {
    out += "\"receipt_version\":" + std::to_string(decision.receipt_version);
    out += ",\"execution_class\":" + json_string(decision.execution_class);
    out += ",\"status\":" + std::to_string(static_cast<int32_t>(decision.status));
    out += ",\"reason\":" + json_string(decision.reason);
    out += ",\"policy\":" + std::to_string(static_cast<uint32_t>(decision.policy));
    out += ",\"policy_name\":" + json_string(policy_name(decision.policy));
    out += ",\"request_id\":" + std::to_string(decision.request_id);
    out += ",\"query_influenced\":" + json_bool(decision.query_influenced);
    out += ",\"abstain\":" + json_bool(decision.abstain);
    out += ",\"selected_answer\":" + json_string(decision.selected_answer);
    out += ",\"selected_member_ids\":";
    out += json_string_array(decision.selected_member_ids);
    out += ",\"selected_score_micro\":" + fixed6(decision.selected_score);
    out += ",\"agreement_micro\":" + fixed6(decision.agreement);
    out += ",\"confidence_micro\":" + fixed6(decision.confidence);
    out += ",\"admitted_members\":" + std::to_string(decision.admitted_members);
    out += ",\"evaluated_candidates\":" + std::to_string(decision.evaluated_candidates);

    out += ",\"members\":[";
    for (size_t i = 0u; i < decision.members.size(); ++i) {
        const MemberOutcome & member = decision.members[i];
        if (i != 0u) {
            out += ",";
        }
        out += "{\"member_id\":" + json_string(member.member_id);
        out += ",\"admitted\":" + json_bool(member.admitted);
        out += ",\"blocked\":" + json_bool(member.blocked);
        out += ",\"downweighted\":" + json_bool(member.downweighted);
        out += ",\"reject_status\":";
        out += std::to_string(static_cast<int32_t>(member.reject_status));
        out += ",\"reject_reason\":" + json_string(member.reject_reason);
        out += ",\"weight_micro\":" + fixed6(member.weight);
        out += ",\"candidate_count\":" + std::to_string(member.candidate_count);
        out += "}";
    }
    out += "]";

    out += ",\"groups\":[";
    for (size_t i = 0u; i < decision.groups.size(); ++i) {
        const AnswerGroup & group = decision.groups[i];
        if (i != 0u) {
            out += ",";
        }
        out += "{\"answer\":" + json_string(group.answer);
        out += ",\"support_micro\":" + fixed6(group.support);
        out += ",\"share_micro\":" + fixed6(group.share);
        out += ",\"member_ids\":" + json_string_array(group.member_ids);
        out += ",\"citations\":" + json_string_array(group.citations);
        out += ",\"verifier_passed\":" + std::to_string(group.verifier_passed);
        out += "}";
    }
    out += "]";

    out += ",\"input_sha256\":" + json_string(decision.input_sha256);
    out += ",\"config_sha256\":" + json_string(decision.config_sha256);
    out += ",\"members_sha256\":" + json_string(decision.members_sha256);
}

std::string canonical_decision_body(const EnsembleDecision & decision) {
    std::string out = "{";
    append_decision_fields(out, decision);
    return out;
}

EnsembleStatus finish(EnsembleDecision & decision, EnsembleStatus status, bool abstain,
                      const std::string & reason = std::string()) {
    decision.status = status;
    decision.abstain = abstain;
    decision.reason = reason.empty() ? status_reason(status) : reason;
    decision.decision_sha256 = sha256_hex(canonical_decision_body(decision));
    return status;
}

// Effective per-candidate member weight in [0, 1]. Uncalibrated members are
// hard-zeroed (downweighted), never silently treated as confident.
double effective_weight(const MemberSpec & member, const AnswerCandidate & candidate,
                        const EnsembleConfig & cfg, double max_cost) {
    if (!(member.calibration > 0.0)) {
        return 0.0;
    }
    const double denominator = cfg.confidence_weight + cfg.calibration_weight +
                               cfg.verifier_weight + cfg.cost_weight;
    if (!(denominator > 0.0)) {
        return 0.0;
    }
    const double verified = candidate.verifier_passed ? candidate.verifier_score : 0.0;
    const double cost_term =
        max_cost > 0.0 ? (member.cost_units / max_cost) * cfg.cost_weight : 0.0;
    double value = cfg.confidence_weight * candidate.confidence +
                   cfg.calibration_weight * (member.calibration * member.base_confidence) +
                   cfg.verifier_weight * verified -
                   cost_term;
    if (value < 0.0) {
        value = 0.0;
    }
    value /= denominator;
    if (value > 1.0) {
        value = 1.0;
    }
    return value;
}

} // namespace

// ---------------------------------------------------------------------------
// Public constants / names
// ---------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * claim_notice() noexcept {
    return "classical CPU deterministic ensemble aggregation prototype; no quantum "
           "algorithm, no quantum speedup claim, synthetic fixtures only";
}

std::string sha256_hex(const std::string & data) {
    return sha256_hex(data.data(), data.size());
}

std::string sha256_hex(const void * data, size_t len) {
    Sha256 hash;
    hash.update(data, len);
    return hash.hex_final();
}

const char * status_reason(EnsembleStatus status) noexcept {
    switch (status) {
        case EnsembleStatus::Ok: return "OK";
        case EnsembleStatus::InvalidArgument: return "RED:invalid-argument";
        case EnsembleStatus::InvalidConfig: return "RED:invalid-config";
        case EnsembleStatus::InvalidRequest: return "RED:invalid-request";
        case EnsembleStatus::NoMembers: return "NODATA:no-members";
        case EnsembleStatus::MalformedMember: return "RED:malformed-member";
        case EnsembleStatus::DuplicateMemberId: return "RED:duplicate-member-id";
        case EnsembleStatus::MalformedCandidate: return "RED:malformed-candidate";
        case EnsembleStatus::NoCandidates: return "NODATA:no-candidates";
        case EnsembleStatus::MemberDisabled: return "NODATA:member-disabled";
        case EnsembleStatus::UnsupportedCapability: return "NODATA:capability-infeasible";
        case EnsembleStatus::ContextInfeasible: return "NODATA:context-infeasible";
        case EnsembleStatus::VramInfeasible: return "NODATA:vram-infeasible";
        case EnsembleStatus::CostInfeasible: return "NODATA:cost-infeasible";
        case EnsembleStatus::TimeInfeasible: return "NODATA:time-infeasible";
        case EnsembleStatus::BudgetInfeasible: return "NODATA:budget-infeasible";
        case EnsembleStatus::RightsQuarantined: return "NODATA:rights-quarantined";
        case EnsembleStatus::MissingVerifier: return "NODATA:missing-verifier";
        case EnsembleStatus::NoWeightedEvidence: return "NODATA:no-weighted-evidence";
        case EnsembleStatus::OutOfDistribution: return "NODATA:out-of-distribution";
        case EnsembleStatus::LowAgreement: return "NODATA:low-agreement";
        case EnsembleStatus::TieUnresolved: return "NODATA:tie-unresolved";
        case EnsembleStatus::LowConfidence: return "NODATA:low-confidence";
        case EnsembleStatus::TamperDetected: return "RED:tamper-detected";
    }
    return "RED:unknown-status";
}

const char * rights_name(RightsClass rights) noexcept {
    switch (rights) {
        case RightsClass::Owned: return "owned";
        case RightsClass::Licensed: return "licensed";
        case RightsClass::UnknownQuarantine: return "unknown-quarantine";
    }
    return "unknown";
}

const char * policy_name(AggregationPolicy policy) noexcept {
    switch (policy) {
        case AggregationPolicy::BestConfidence: return "best-confidence";
        case AggregationPolicy::WeightedVote: return "weighted-vote";
        case AggregationPolicy::VerifierGatedConsensus: return "verifier-gated-consensus";
        case AggregationPolicy::DiversityAware: return "diversity-aware";
        case AggregationPolicy::SingleBestModel: return "control-single-best-model";
        case AggregationPolicy::UniformVote: return "control-uniform-vote";
    }
    return "unknown";
}

bool is_control(AggregationPolicy policy) noexcept {
    return policy == AggregationPolicy::SingleBestModel ||
           policy == AggregationPolicy::UniformVote;
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

EnsembleStatus validate_config(const EnsembleConfig & cfg, std::string * reason) noexcept {
    if (static_cast<uint32_t>(cfg.policy) >
        static_cast<uint32_t>(AggregationPolicy::UniformVote)) {
        reject(reason, "RED:invalid-config:policy");
        return EnsembleStatus::InvalidConfig;
    }
    if (!in_unit(cfg.min_agreement)) {
        reject(reason, "RED:invalid-config:min-agreement");
        return EnsembleStatus::InvalidConfig;
    }
    if (!in_unit(cfg.min_confidence)) {
        reject(reason, "RED:invalid-config:min-confidence");
        return EnsembleStatus::InvalidConfig;
    }
    const double weights[] = {
        cfg.confidence_weight, cfg.calibration_weight, cfg.verifier_weight, cfg.cost_weight,
    };
    for (double weight : weights) {
        if (!is_finite(weight) || weight < 0.0 || weight > kHardMaxWeight) {
            reject(reason, "RED:invalid-config:weights");
            return EnsembleStatus::InvalidConfig;
        }
    }
    if (!(cfg.confidence_weight + cfg.calibration_weight + cfg.verifier_weight > 0.0)) {
        reject(reason, "RED:invalid-config:zero-weights");
        return EnsembleStatus::InvalidConfig;
    }
    if (cfg.max_members < 1u || cfg.max_members > kHardMaxMemberCap) {
        reject(reason, "RED:invalid-config:max-members");
        return EnsembleStatus::InvalidConfig;
    }
    if (!is_finite(cfg.cost_budget_units) || cfg.cost_budget_units < 0.0 ||
        cfg.cost_budget_units > kHardMaxCostUnits) {
        reject(reason, "RED:invalid-config:cost-budget");
        return EnsembleStatus::InvalidConfig;
    }
    if (!is_finite(cfg.time_budget_ms) || cfg.time_budget_ms < 0.0 ||
        cfg.time_budget_ms > kHardMaxLatencyMs) {
        reject(reason, "RED:invalid-config:time-budget");
        return EnsembleStatus::InvalidConfig;
    }
    if (cfg.required_context_tokens > kHardMaxContextTokens) {
        reject(reason, "RED:invalid-config:required-context");
        return EnsembleStatus::InvalidConfig;
    }
    if (cfg.required_capability.size() > kHardMaxCapabilityLength) {
        reject(reason, "RED:invalid-config:required-capability");
        return EnsembleStatus::InvalidConfig;
    }
    clear_reason(reason);
    return EnsembleStatus::Ok;
}

EnsembleStatus validate_members(const std::vector<MemberSpec> & members,
                                std::string * reason) {
    if (members.empty()) {
        reject(reason, "NODATA:no-members");
        return EnsembleStatus::NoMembers;
    }
    if (members.size() > kHardMaxMembers) {
        reject(reason, "RED:malformed-member:too-many");
        return EnsembleStatus::MalformedMember;
    }
    std::vector<std::string> seen;
    seen.reserve(members.size());
    for (const MemberSpec & member : members) {
        if (member.id.empty() || member.id.size() > kHardMaxMemberIdLength) {
            reject(reason, "RED:malformed-member:id");
            return EnsembleStatus::MalformedMember;
        }
        if (std::find(seen.begin(), seen.end(), member.id) != seen.end()) {
            reject(reason, "RED:duplicate-member-id");
            return EnsembleStatus::DuplicateMemberId;
        }
        seen.push_back(member.id);
        if (member.capability.size() > kHardMaxCapabilityLength) {
            reject(reason, "RED:malformed-member:capability");
            return EnsembleStatus::MalformedMember;
        }
        if (!in_unit(member.base_confidence) || !in_unit(member.calibration)) {
            reject(reason, "RED:malformed-member:confidence");
            return EnsembleStatus::MalformedMember;
        }
        if (!is_finite(member.cost_units) || member.cost_units < 0.0 ||
            member.cost_units > kHardMaxCostUnits) {
            reject(reason, "RED:malformed-member:cost");
            return EnsembleStatus::MalformedMember;
        }
        if (!is_finite(member.latency_ms) || member.latency_ms < 0.0 ||
            member.latency_ms > kHardMaxLatencyMs) {
            reject(reason, "RED:malformed-member:latency");
            return EnsembleStatus::MalformedMember;
        }
        if (member.context_tokens > kHardMaxContextTokens) {
            reject(reason, "RED:malformed-member:context");
            return EnsembleStatus::MalformedMember;
        }
        if (static_cast<uint32_t>(member.rights) >
            static_cast<uint32_t>(RightsClass::UnknownQuarantine)) {
            reject(reason, "RED:malformed-member:rights");
            return EnsembleStatus::MalformedMember;
        }
    }
    clear_reason(reason);
    return EnsembleStatus::Ok;
}

EnsembleStatus validate_request(const EnsembleRequest & request,
                                const std::vector<MemberSpec> & members,
                                std::string * reason) {
    if (request.request_id == 0u) {
        reject(reason, "RED:invalid-request:request-id");
        return EnsembleStatus::InvalidArgument;
    }
    if (request.query.size() > kHardMaxQueryLength) {
        reject(reason, "RED:invalid-request:query");
        return EnsembleStatus::InvalidRequest;
    }
    if (request.candidates.empty()) {
        reject(reason, "NODATA:no-candidates");
        return EnsembleStatus::NoCandidates;
    }
    if (request.candidates.size() > kHardMaxCandidates) {
        reject(reason, "RED:malformed-candidate:too-many");
        return EnsembleStatus::MalformedCandidate;
    }
    for (const AnswerCandidate & candidate : request.candidates) {
        bool known = false;
        for (const MemberSpec & member : members) {
            if (member.id == candidate.member_id) {
                known = true;
                break;
            }
        }
        if (!known) {
            reject(reason, "RED:malformed-candidate:unknown-member");
            return EnsembleStatus::MalformedCandidate;
        }
        if (candidate.answer.empty() || candidate.answer.size() > kHardMaxAnswerLength) {
            reject(reason, "RED:malformed-candidate:answer");
            return EnsembleStatus::MalformedCandidate;
        }
        if (candidate.evidence.size() > kHardMaxEvidenceLength) {
            reject(reason, "RED:malformed-candidate:evidence");
            return EnsembleStatus::MalformedCandidate;
        }
        if (!in_unit(candidate.confidence) || !in_unit(candidate.verifier_score)) {
            reject(reason, "RED:malformed-candidate:confidence");
            return EnsembleStatus::MalformedCandidate;
        }
        if (candidate.citations.size() > kHardMaxCitations) {
            reject(reason, "RED:malformed-candidate:citations");
            return EnsembleStatus::MalformedCandidate;
        }
        for (const std::string & citation : candidate.citations) {
            if (citation.empty() || citation.size() > kHardMaxCitationLength) {
                reject(reason, "RED:malformed-candidate:citation");
                return EnsembleStatus::MalformedCandidate;
            }
        }
    }
    clear_reason(reason);
    return EnsembleStatus::Ok;
}

// ---------------------------------------------------------------------------
// Aggregate
// ---------------------------------------------------------------------------

EnsembleStatus aggregate(const EnsembleRequest & request,
                         const std::vector<MemberSpec> & members,
                         const EnsembleConfig & cfg,
                         EnsembleDecision & out) {
    out = EnsembleDecision{};
    out.policy = cfg.policy;
    out.request_id = request.request_id;
    out.query_influenced = !is_control(cfg.policy);
    out.input_sha256 = sha256_hex(canonical_request(request));
    out.config_sha256 = sha256_hex(canonical_config(cfg));
    out.members_sha256 = sha256_hex(canonical_members(members));

    std::string reason;
    EnsembleStatus status = validate_config(cfg, &reason);
    if (status != EnsembleStatus::Ok) {
        return finish(out, status, false, reason);
    }
    status = validate_members(members, &reason);
    if (status != EnsembleStatus::Ok) {
        return finish(out, status, false, reason);
    }
    status = validate_request(request, members, &reason);
    if (status != EnsembleStatus::Ok) {
        return finish(out, status, false, reason);
    }

    // ---- member admission -------------------------------------------------
    out.members.resize(members.size());
    for (size_t i = 0u; i < members.size(); ++i) {
        out.members[i].member_id = members[i].id;
    }

    std::vector<bool> has_candidate(members.size(), false);
    for (const AnswerCandidate & candidate : request.candidates) {
        for (size_t i = 0u; i < members.size(); ++i) {
            if (members[i].id == candidate.member_id) {
                has_candidate[i] = true;
                break;
            }
        }
    }

    std::vector<size_t> feasible;
    uint32_t quarantined = 0u;
    uint32_t capability_failed = 0u;
    uint32_t context_failed = 0u;
    uint32_t disabled = 0u;
    for (size_t i = 0u; i < members.size(); ++i) {
        const MemberSpec & member = members[i];
        MemberOutcome & outcome = out.members[i];
        if (!has_candidate[i]) {
            outcome.reject_status = EnsembleStatus::NoCandidates;
            outcome.reject_reason = "NODATA:no-candidate";
            continue;
        }
        if (!member.enabled) {
            outcome.reject_status = EnsembleStatus::MemberDisabled;
            outcome.reject_reason = "NODATA:member-disabled";
            outcome.blocked = true;
            ++disabled;
            continue;
        }
        if (member.rights == RightsClass::UnknownQuarantine) {
            outcome.reject_status = EnsembleStatus::RightsQuarantined;
            outcome.reject_reason = "NODATA:quarantined-member";
            outcome.blocked = true;
            ++quarantined;
            continue;
        }
        if (!cfg.required_capability.empty() && member.capability != cfg.required_capability) {
            outcome.reject_status = EnsembleStatus::UnsupportedCapability;
            outcome.reject_reason = "NODATA:capability-infeasible";
            ++capability_failed;
            continue;
        }
        if (member.context_tokens < cfg.required_context_tokens) {
            outcome.reject_status = EnsembleStatus::ContextInfeasible;
            outcome.reject_reason = "NODATA:context-infeasible";
            ++context_failed;
            continue;
        }
        feasible.push_back(i);
    }

    // Cheapest-first stable admission: cost, then VRAM, then latency, then id.
    std::sort(feasible.begin(), feasible.end(), [&members](size_t a, size_t b) {
        const MemberSpec & left = members[a];
        const MemberSpec & right = members[b];
        if (left.cost_units != right.cost_units) {
            return left.cost_units < right.cost_units;
        }
        if (left.vram_mb != right.vram_mb) {
            return left.vram_mb < right.vram_mb;
        }
        if (left.latency_ms != right.latency_ms) {
            return left.latency_ms < right.latency_ms;
        }
        return left.id < right.id;
    });

    uint64_t used_vram = 0u;
    double used_cost = 0.0;
    double used_time = 0.0;
    uint32_t admitted = 0u;
    uint32_t budget_blocked = 0u;
    for (size_t index : feasible) {
        const MemberSpec & member = members[index];
        MemberOutcome & outcome = out.members[index];
        if (admitted >= cfg.max_members) {
            outcome.reject_status = EnsembleStatus::BudgetInfeasible;
            outcome.reject_reason = "NODATA:member-cap-reached";
            ++budget_blocked;
            continue;
        }
        const bool vram_ok =
            cfg.vram_budget_mb == 0u ||
            (used_vram <= cfg.vram_budget_mb && member.vram_mb <= cfg.vram_budget_mb - used_vram);
        const bool cost_ok =
            cfg.cost_budget_units == 0.0 ||
            used_cost + member.cost_units <= cfg.cost_budget_units + 1e-9;
        const bool time_ok =
            cfg.time_budget_ms == 0.0 ||
            used_time + member.latency_ms <= cfg.time_budget_ms + 1e-9;
        if (!vram_ok || !cost_ok || !time_ok) {
            outcome.reject_status = !vram_ok
                                        ? EnsembleStatus::VramInfeasible
                                        : (!cost_ok ? EnsembleStatus::CostInfeasible
                                                    : EnsembleStatus::TimeInfeasible);
            outcome.reject_reason = status_reason(outcome.reject_status);
            ++budget_blocked;
            continue;
        }
        outcome.admitted = true;
        outcome.reject_status = EnsembleStatus::Ok;
        outcome.reject_reason = "OK";
        used_vram += member.vram_mb;
        used_cost += member.cost_units;
        used_time += member.latency_ms;
        ++admitted;
    }
    out.admitted_members = admitted;

    if (admitted == 0u) {
        if (budget_blocked > 0u) {
            return finish(out, EnsembleStatus::BudgetInfeasible, false,
                          "NODATA:budget-infeasible");
        }
        if (quarantined > 0u) {
            return finish(out, EnsembleStatus::RightsQuarantined, false,
                          "NODATA:rights-quarantined");
        }
        if (capability_failed > 0u) {
            return finish(out, EnsembleStatus::UnsupportedCapability, false,
                          "NODATA:capability-infeasible");
        }
        if (context_failed > 0u) {
            return finish(out, EnsembleStatus::ContextInfeasible, false,
                          "NODATA:context-infeasible");
        }
        if (disabled > 0u) {
            return finish(out, EnsembleStatus::MemberDisabled, false,
                          "NODATA:no-enabled-members");
        }
        return finish(out, EnsembleStatus::NoMembers, false, "NODATA:no-members");
    }

    // ---- candidate evaluation ---------------------------------------------
    struct Contribution {
        double weight = 0.0;
        std::string evidence;
    };

    std::map<std::string, size_t> member_index;
    double max_cost = 0.0;
    for (size_t i = 0u; i < members.size(); ++i) {
        if (!out.members[i].admitted) {
            continue;
        }
        member_index[members[i].id] = i;
        max_cost = std::max(max_cost, members[i].cost_units);
    }

    std::map<std::string, std::map<std::string, Contribution>> by_answer;
    std::map<std::string, std::set<std::string>> group_citations;
    std::map<std::string, std::set<std::string>> group_members;
    std::map<std::string, std::set<std::string>> group_verified_members;
    std::map<std::string, double> member_best;
    std::map<std::string, std::string> member_best_answer;

    const bool gate_verifier = cfg.policy == AggregationPolicy::VerifierGatedConsensus ||
                               cfg.require_verifier;
    uint32_t ood_count = 0u;
    uint32_t gated_count = 0u;
    uint32_t eligible = 0u;

    for (const AnswerCandidate & candidate : request.candidates) {
        const auto found = member_index.find(candidate.member_id);
        if (found == member_index.end()) {
            continue;
        }
        const size_t index = found->second;
        const MemberSpec & member = members[index];
        MemberOutcome & outcome = out.members[index];
        ++outcome.candidate_count;
        if (candidate.out_of_distribution) {
            ++ood_count;
            continue;
        }
        if (gate_verifier && !candidate.verifier_passed) {
            ++gated_count;
            continue;
        }
        const double weight = effective_weight(member, candidate, cfg, max_cost);
        if (weight <= 0.0) {
            outcome.downweighted = true;
            continue;
        }
        ++eligible;
        outcome.weight = std::max(outcome.weight, weight);

        Contribution & slot = by_answer[candidate.answer][member.id];
        if (weight > slot.weight) {
            slot.weight = weight;
            slot.evidence = candidate.evidence.empty() ? member.id : candidate.evidence;
        }
        group_members[candidate.answer].insert(member.id);
        group_citations[candidate.answer].insert(candidate.citations.begin(),
                                                candidate.citations.end());
        if (candidate.verifier_passed) {
            group_verified_members[candidate.answer].insert(member.id);
        }
        if (weight > member_best[member.id]) {
            member_best[member.id] = weight;
            member_best_answer[member.id] = candidate.answer;
        }
    }
    out.evaluated_candidates = eligible;

    if (by_answer.empty()) {
        if (gated_count > 0u) {
            return finish(out, EnsembleStatus::MissingVerifier, true, "NODATA:missing-verifier");
        }
        if (ood_count > 0u) {
            return finish(out, EnsembleStatus::OutOfDistribution, true,
                          "NODATA:out-of-distribution");
        }
        return finish(out, EnsembleStatus::NoWeightedEvidence, true,
                      "NODATA:no-weighted-evidence");
    }

    // ---- group support -----------------------------------------------------
    std::vector<AnswerGroup> groups;
    double total_support = 0.0;
    for (const auto & entry : by_answer) {
        const std::string & answer = entry.first;
        const std::map<std::string, Contribution> & contributions = entry.second;
        AnswerGroup group;
        group.answer = answer;
        for (const auto & member_entry : contributions) {
            group.member_ids.push_back(member_entry.first);
        }
        std::sort(group.member_ids.begin(), group.member_ids.end());
        const auto citations = group_citations.find(answer);
        if (citations != group_citations.end()) {
            group.citations.assign(citations->second.begin(), citations->second.end());
        }
        const auto verified = group_verified_members.find(answer);
        if (verified != group_verified_members.end()) {
            group.verifier_passed = static_cast<uint32_t>(verified->second.size());
        }

        double support = 0.0;
        switch (cfg.policy) {
            case AggregationPolicy::UniformVote:
                support = static_cast<double>(group.member_ids.size());
                break;
            case AggregationPolicy::DiversityAware: {
                std::map<std::string, double> by_evidence;
                for (const auto & member_entry : contributions) {
                    const Contribution & contribution = member_entry.second;
                    double & best = by_evidence[contribution.evidence];
                    best = std::max(best, contribution.weight);
                }
                for (const auto & evidence_entry : by_evidence) {
                    support += evidence_entry.second;
                }
                break;
            }
            case AggregationPolicy::BestConfidence:
            case AggregationPolicy::SingleBestModel:
                for (const auto & member_entry : contributions) {
                    support = std::max(support, member_entry.second.weight);
                }
                break;
            case AggregationPolicy::WeightedVote:
            case AggregationPolicy::VerifierGatedConsensus:
                for (const auto & member_entry : contributions) {
                    support += member_entry.second.weight;
                }
                break;
        }
        group.support = support;
        total_support += support;
        groups.push_back(group);
    }
    for (AnswerGroup & group : groups) {
        group.share = total_support > 0.0 ? group.support / total_support : 0.0;
    }
    out.groups = groups;

    // ---- control: single best model ---------------------------------------
    if (cfg.policy == AggregationPolicy::SingleBestModel) {
        std::string best_member;
        double best_weight = -1.0;
        for (const auto & entry : member_best) {
            const bool better = entry.second > best_weight + 1e-12;
            const bool tie_break = std::fabs(entry.second - best_weight) <= 1e-12 &&
                                   (best_member.empty() || entry.first < best_member);
            if (better || tie_break) {
                best_weight = entry.second;
                best_member = entry.first;
            }
        }
        const auto answer_it = member_best_answer.find(best_member);
        const std::string best_answer =
            answer_it == member_best_answer.end() ? std::string() : answer_it->second;
        std::set<std::string> all_members;
        for (const auto & entry : group_members) {
            all_members.insert(entry.second.begin(), entry.second.end());
        }
        const auto winner_members = group_members.find(best_answer);
        const size_t agreeing =
            winner_members == group_members.end() ? 0u : winner_members->second.size();
        out.agreement = all_members.empty()
                            ? 0.0
                            : static_cast<double>(agreeing) /
                                  static_cast<double>(all_members.size());
        out.selected_answer = best_answer;
        out.selected_member_ids = {best_member};
        out.selected_score = best_weight;
        const auto spec = member_index.find(best_member);
        out.confidence =
            out.agreement *
            (spec == member_index.end()
                 ? 0.0
                 : members[spec->second].calibration * members[spec->second].base_confidence);
        return finish(out, EnsembleStatus::Ok, false);
    }

    // ---- winner / tie ------------------------------------------------------
    size_t winner = 0u;
    for (size_t i = 1u; i < groups.size(); ++i) {
        if (groups[i].support > groups[winner].support + 1e-9) {
            winner = i;
        }
    }
    double runner_up = 0.0;
    for (size_t i = 0u; i < groups.size(); ++i) {
        if (i != winner) {
            runner_up = std::max(runner_up, groups[i].support);
        }
    }
    const bool tie = groups.size() > 1u &&
                     std::fabs(groups[winner].support - runner_up) <= 1e-9;
    const double provisional_agreement =
        total_support > 0.0 ? groups[winner].support / total_support : 0.0;

    if (tie && cfg.abstain_on_tie) {
        out.agreement = provisional_agreement;
        return finish(out, EnsembleStatus::TieUnresolved, true, "NODATA:tie-unresolved");
    }
    if (tie) {
        size_t best = winner;
        for (size_t i = 0u; i < groups.size(); ++i) {
            if (std::fabs(groups[i].support - groups[winner].support) <= 1e-9 &&
                groups[i].answer < groups[best].answer) {
                best = i;
            }
        }
        winner = best;
    }

    out.agreement = total_support > 0.0 ? groups[winner].support / total_support : 0.0;

    if (!is_control(cfg.policy) && cfg.abstain_on_disagreement &&
        out.agreement < cfg.min_agreement) {
        return finish(out, EnsembleStatus::LowAgreement, true, "NODATA:low-agreement");
    }

    double quality_sum = 0.0;
    for (const std::string & member_id : groups[winner].member_ids) {
        const auto spec = member_index.find(member_id);
        if (spec != member_index.end()) {
            quality_sum += members[spec->second].calibration * members[spec->second].base_confidence;
        }
    }
    const double mean_quality =
        groups[winner].member_ids.empty()
            ? 0.0
            : quality_sum / static_cast<double>(groups[winner].member_ids.size());
    out.confidence = out.agreement * mean_quality;

    if (!is_control(cfg.policy) && out.confidence < cfg.min_confidence) {
        return finish(out, EnsembleStatus::LowConfidence, true, "NODATA:low-confidence");
    }

    out.selected_answer = groups[winner].answer;
    out.selected_member_ids = groups[winner].member_ids;
    out.selected_score = groups[winner].support;
    return finish(out, EnsembleStatus::Ok, false);
}

// ---------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------

bool verify_receipt(const EnsembleDecision & decision) {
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

std::string canonical_receipt_json(const EnsembleDecision & decision) {
    std::string out = canonical_decision_body(decision);
    out += ",\"decision_sha256\":" + json_string(decision.decision_sha256);
    out += "}";
    return out;
}

} // namespace ensemble
} // namespace cyber_llama
