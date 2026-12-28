// cyber-llama deterministic non-deductive reasoning-mode engines (R248).
// Clean-room C++17 prototype: classical CPU only, standard library only,
// no quantum/physical claims. See reason_modes.hpp for the contract.

#include "cyber_llama/reason_modes.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace reason_modes {

// -----------------------------------------------------------------------------
// Shared deterministic helpers
// -----------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok:                   return "OK";
        case Status::InvalidArgument:      return "ERROR:invalid-argument";
        case Status::Underdetermined:      return "NODATA:underdetermined";
        case Status::Inconsistent:         return "RED:inconsistent";
        case Status::Unidentifiable:       return "NODATA:unidentifiable";
        case Status::InsufficientEvidence: return "NODATA:insufficient-structural-evidence";
        case Status::Tampered:             return "NODATA:tampered";
        case Status::BudgetExhausted:      return "NODATA:budget-exhausted";
        case Status::Conflict:             return "RED:unresolved-conflict";
        case Status::NoExplanation:        return "NODATA:no-consistent-explanation";
    }
    return "ERROR:unknown-status";
}

std::string literal_key(const Literal & literal) {
    return literal.negated ? ("!" + literal.atom) : literal.atom;
}

const char * causal_op_name(CausalOp op) noexcept {
    switch (op) {
        case CausalOp::Constant:    return "Constant";
        case CausalOp::Copy:        return "Copy";
        case CausalOp::Sum:         return "Sum";
        case CausalOp::Product:     return "Product";
        case CausalOp::Difference:  return "Difference";
        case CausalOp::ThresholdGt: return "ThresholdGt";
    }
    return "Unknown";
}

namespace {

constexpr uint32_t kMaxAbductionAbducibles = 64u;
constexpr uint32_t kMaxAbductionObservations = 256u;
constexpr uint32_t kMaxAbductionRules = 256u;
constexpr uint32_t kMaxAbductionFacts = 256u;
constexpr uint32_t kMaxAbductionExclusions = 256u;

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4), lowercase hex.
// ---------------------------------------------------------------------------

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

class Sha256 {
public:
    Sha256() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
    }

    void update(const uint8_t * data, size_t len) {
        total_ += len;
        while (len > 0) {
            const size_t take = std::min<size_t>(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            data += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    std::string hex_digest() {
        const uint64_t bits = total_ * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0u;
        while (buf_len_ != 56u) {
            update(&zero, 1);
        }
        uint8_t len_bytes[8];
        for (uint32_t i = 0; i < 8u; ++i) {
            len_bytes[i] = static_cast<uint8_t>((bits >> (56u - 8u * i)) & 0xffu);
        }
        update(len_bytes, 8);
        static const char * kHex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t w : h_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(kHex[(w >> shift) & 0xfu]);
            }
        }
        return out;
    }

private:
    void compress(const uint8_t * p) {
        uint32_t w[64];
        for (uint32_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(p[4u * i]) << 24u) |
                   (static_cast<uint32_t>(p[4u * i + 1u]) << 16u) |
                   (static_cast<uint32_t>(p[4u * i + 2u]) << 8u) |
                   static_cast<uint32_t>(p[4u * i + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7) ^ rotr32(w[i - 15u], 18) ^
                                (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2u], 17) ^ rotr32(w[i - 2u], 19) ^
                                (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + kSha256K[i] + w[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8];
    uint8_t buf_[64] = {};
    size_t buf_len_ = 0;
    uint64_t total_ = 0;
};

// ---------------------------------------------------------------------------
// Canonical JSON fragments
// ---------------------------------------------------------------------------

std::string j_escape(std::string_view s) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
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

std::string j_bool(bool value) { return value ? "true" : "false"; }
std::string j_int64(int64_t value) { return std::to_string(value); }
std::string j_uint32(uint32_t value) { return std::to_string(value); }
std::string j_int32(int32_t value) { return std::to_string(value); }

void jf(std::string & out, bool & first, const char * key,
        const std::string & encoded_value) {
    if (!first) out.push_back(',');
    first = false;
    out += j_escape(key);
    out.push_back(':');
    out += encoded_value;
}

std::string j_str_array(const std::vector<std::string> & values) {
    std::string out = "[";
    bool first = true;
    for (const auto & v : values) {
        if (!first) out.push_back(',');
        first = false;
        out += j_escape(v);
    }
    out.push_back(']');
    return out;
}

std::string j_provenance(const Provenance & prov) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "source", j_escape(prov.source));
    jf(out, first, "anchor", j_escape(prov.anchor));
    jf(out, first, "digest", j_escape(prov.digest));
    out.push_back('}');
    return out;
}

std::string j_witness(const Witness & witness) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "kind", j_escape(witness.kind));
    jf(out, first, "key", j_escape(witness.key));
    jf(out, first, "value", j_escape(witness.value));
    jf(out, first, "note", j_escape(witness.note));
    out.push_back('}');
    return out;
}

std::string j_witness_array(const std::vector<Witness> & witnesses) {
    std::string out = "[";
    bool first = true;
    for (const auto & w : witnesses) {
        if (!first) out.push_back(',');
        first = false;
        out += j_witness(w);
    }
    out.push_back(']');
    return out;
}

std::string j_certificate(const Certificate & cert) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "mode", j_escape(cert.mode));
    jf(out, first, "scope", j_escape(cert.scope));
    jf(out, first, "claim", j_escape(cert.claim));
    jf(out, first, "steps", j_str_array(cert.steps));
    jf(out, first, "witnesses", j_witness_array(cert.witnesses));
    jf(out, first, "finite_domain_only", j_bool(cert.finite_domain_only));
    jf(out, first, "unbounded_claim", j_bool(cert.unbounded_claim));
    out.push_back('}');
    return out;
}

std::string j_control(const Control & control) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "enabled", j_bool(control.enabled));
    jf(out, first, "baseline_ran", j_bool(control.baseline_ran));
    jf(out, first, "baseline_agrees", j_bool(control.baseline_agrees));
    jf(out, first, "baseline_would_accept", j_bool(control.baseline_would_accept));
    jf(out, first, "baseline_name", j_escape(control.baseline_name));
    jf(out, first, "detail", j_escape(control.detail));
    out.push_back('}');
    return out;
}

std::string j_literal(const Literal & literal) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "atom", j_escape(literal.atom));
    jf(out, first, "negated", j_bool(literal.negated));
    out.push_back('}');
    return out;
}

void seal_receipt(Receipt & receipt, const std::string & canonical) {
    receipt.canonical_json = canonical;
    receipt.sha256 = sha256_hex(canonical);
}

std::string join_commas(const std::vector<std::string> & values) {
    std::string out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += values[i];
    }
    return out;
}

std::string prov_tag(const Provenance & prov) {
    if (prov.empty()) return "";
    std::string out = "src=" + prov.source + ";anchor=" + prov.anchor;
    if (!prov.digest.empty()) out += ";digest=" + prov.digest;
    return out;
}

bool valid_ppm(int32_t value) { return value >= 0 && value <= 1000000; }

int64_t sat_add(int64_t a, int64_t b) {
    __int128 v = static_cast<__int128>(a) + static_cast<__int128>(b);
    if (v > static_cast<__int128>(INT64_MAX)) return INT64_MAX;
    if (v < static_cast<__int128>(INT64_MIN)) return INT64_MIN;
    return static_cast<int64_t>(v);
}

int64_t sat_sub(int64_t a, int64_t b) {
    __int128 v = static_cast<__int128>(a) - static_cast<__int128>(b);
    if (v > static_cast<__int128>(INT64_MAX)) return INT64_MAX;
    if (v < static_cast<__int128>(INT64_MIN)) return INT64_MIN;
    return static_cast<int64_t>(v);
}

int64_t sat_mul(int64_t a, int64_t b) {
    __int128 v = static_cast<__int128>(a) * static_cast<__int128>(b);
    if (v > static_cast<__int128>(INT64_MAX)) return INT64_MAX;
    if (v < static_cast<__int128>(INT64_MIN)) return INT64_MIN;
    return static_cast<int64_t>(v);
}

// =============================================================================
// 1. Abduction
// =============================================================================

struct AbdAtom {
    std::string atom;
    int64_t cost = 1;
    int32_t prior_ppm = 500000;
    Provenance provenance;
};

struct AbdCandidate {
    AbductionExplanation explanation;
    std::string rank_key;
    std::string assumptions_joined;
};

bool abduction_validate(const AbductionProblem & problem,
                        const AbductionConfig & config, std::string & why) {
    if (config.max_assumptions < 1 ||
        config.max_assumptions > kHardMaxAbductionAssumptions) {
        why = "max_assumptions out of bounds";
        return false;
    }
    if (config.max_explanations < 1 ||
        config.max_explanations > kHardMaxAbductionExplanations) {
        why = "max_explanations out of bounds";
        return false;
    }
    if (config.max_search_nodes < 1 ||
        config.max_search_nodes > kHardMaxAbductionSubsets) {
        why = "max_search_nodes out of bounds";
        return false;
    }
    if (config.max_derivations < 1 ||
        config.max_derivations > kHardMaxAbductionDerivations) {
        why = "max_derivations out of bounds";
        return false;
    }
    if (problem.observations.size() > kMaxAbductionObservations ||
        problem.abducibles.size() > kMaxAbductionAbducibles ||
        problem.rules.size() > kMaxAbductionRules ||
        problem.exclusions.size() > kMaxAbductionExclusions ||
        problem.known_facts.size() > kMaxAbductionFacts) {
        why = "problem exceeds hard bounds";
        return false;
    }
    for (const auto & obs : problem.observations) {
        if (obs.atom.empty()) {
            why = "empty observation atom";
            return false;
        }
    }
    std::set<std::string> atoms;
    for (const auto & abd : problem.abducibles) {
        if (abd.atom.empty() || abd.parsimony_cost < 0 ||
            abd.parsimony_cost > 1000000 || !valid_ppm(abd.prior_ppm)) {
            why = "invalid abducible";
            return false;
        }
        if (!atoms.insert(abd.atom).second) {
            why = "duplicate abducible atom";
            return false;
        }
    }
    std::set<std::string> rule_ids;
    for (const auto & rule : problem.rules) {
        if (rule.id.empty() || rule.conclusion.empty() ||
            !valid_ppm(rule.strength_ppm)) {
            why = "invalid rule";
            return false;
        }
        if (!rule_ids.insert(rule.id).second) {
            why = "duplicate rule id";
            return false;
        }
        std::set<std::string> prem;
        for (const auto & p : rule.premises) {
            if (p.empty()) {
                why = "empty rule premise";
                return false;
            }
            if (!prem.insert(p).second) {
                why = "duplicate rule premise";
                return false;
            }
        }
    }
    for (const auto & fact : problem.known_facts) {
        if (fact.empty()) {
            why = "empty known fact";
            return false;
        }
    }
    for (const auto & ex : problem.exclusions) {
        if (ex.a.empty() || ex.b.empty()) {
            why = "empty exclusion atom";
            return false;
        }
    }
    return true;
}

std::string abduction_input_canonical(const AbductionProblem & p,
                                      const AbductionConfig & c) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    jf(out, first, "max_assumptions", j_uint32(c.max_assumptions));
    jf(out, first, "max_explanations", j_uint32(c.max_explanations));
    jf(out, first, "max_search_nodes", j_uint32(c.max_search_nodes));
    jf(out, first, "max_derivations", j_uint32(c.max_derivations));
    jf(out, first, "require_unique_best", j_bool(c.require_unique_best));
    jf(out, first, "matched_control", j_bool(c.matched_control));
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & o : p.observations) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "atom", j_escape(o.atom));
            jf(x, ff, "provenance", j_provenance(o.provenance));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "observations", arr);
    }
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & a : p.abducibles) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "atom", j_escape(a.atom));
            jf(x, ff, "parsimony_cost", j_int64(a.parsimony_cost));
            jf(x, ff, "prior_ppm", j_int32(a.prior_ppm));
            jf(x, ff, "provenance", j_provenance(a.provenance));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "abducibles", arr);
    }
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & r : p.rules) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "id", j_escape(r.id));
            jf(x, ff, "premises", j_str_array(r.premises));
            jf(x, ff, "conclusion", j_escape(r.conclusion));
            jf(x, ff, "strength_ppm", j_int32(r.strength_ppm));
            jf(x, ff, "provenance", j_provenance(r.provenance));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "rules", arr);
    }
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & e : p.exclusions) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "a", j_escape(e.a));
            jf(x, ff, "b", j_escape(e.b));
            jf(x, ff, "provenance", j_provenance(e.provenance));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "exclusions", arr);
    }
    jf(out, first, "known_facts", j_str_array(p.known_facts));
    out.push_back('}');
    return out;
}

std::string abd_rank_key(const AbductionExplanation & e) {
    return std::to_string(e.parsimony_cost) + ":" +
           std::to_string(e.assumption_count) + ":" +
           std::to_string(e.prior_support_ppm) + ":" +
           std::to_string(e.rule_support_ppm);
}

bool abd_rank_less(const AbdCandidate & a, const AbdCandidate & b) {
    if (a.explanation.parsimony_cost != b.explanation.parsimony_cost)
        return a.explanation.parsimony_cost < b.explanation.parsimony_cost;
    if (a.explanation.assumption_count != b.explanation.assumption_count)
        return a.explanation.assumption_count < b.explanation.assumption_count;
    if (a.explanation.prior_support_ppm != b.explanation.prior_support_ppm)
        return a.explanation.prior_support_ppm > b.explanation.prior_support_ppm;
    if (a.explanation.rule_support_ppm != b.explanation.rule_support_ppm)
        return a.explanation.rule_support_ppm > b.explanation.rule_support_ppm;
    return a.explanation.assumptions < b.explanation.assumptions;
}

} // namespace

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.hex_digest();
}

bool verify_receipt(const Receipt & receipt) {
    if (receipt.sha256.empty() || receipt.canonical_json.empty()) return false;
    return sha256_hex(receipt.canonical_json) == receipt.sha256;
}

AbductionResult abduce(const AbductionProblem & problem,
                       const AbductionConfig & config) {
    AbductionResult result;
    result.input_sha256 = sha256_hex(abduction_input_canonical(problem, config));
    result.certificate.mode = "abduction";
    result.certificate.scope = "finite-candidate-pool-and-declared-rules";
    result.certificate.finite_domain_only = true;
    result.certificate.unbounded_claim = false;
    result.control.enabled = config.matched_control;
    result.control.baseline_name =
        "first-consistent-lexicographic-subset-ignores-parsimony-prior";

    std::string why;
    if (!abduction_validate(problem, config, why)) {
        result.status = Status::InvalidArgument;
        result.certificate.claim = std::string("invalid input: ") + why;
        result.certificate.witnesses.push_back(
            {"validation", "invalid-argument", why, ""});
        result.control.baseline_ran = false;
        result.control.detail = "invalid input; baseline not run";
        seal_receipt(result.receipt, canonical_abduction_result(result));
        return result;
    }
    if (!config.expected_input_sha256.empty() &&
        config.expected_input_sha256 != result.input_sha256) {
        result.status = Status::Tampered;
        result.certificate.claim = "input digest mismatch; tamper guard refused";
        result.certificate.witnesses.push_back(
            {"tamper", "input_sha256", result.input_sha256,
             "expected=" + config.expected_input_sha256});
        result.control.baseline_ran = false;
        result.control.detail = "tampered input; baseline not run";
        seal_receipt(result.receipt, canonical_abduction_result(result));
        return result;
    }
    if (problem.observations.empty()) {
        result.status = Status::Underdetermined;
        result.certificate.claim = "no observations supplied; underdetermined";
        result.certificate.witnesses.push_back(
            {"empty-observations", "observations", "0", "nothing to explain"});
        result.control.baseline_ran = true;
        result.control.baseline_would_accept = false;
        result.control.baseline_agrees = false;
        result.control.detail = "baseline had no observation goal";
        seal_receipt(result.receipt, canonical_abduction_result(result));
        return result;
    }

    // Canonical working copies (deterministic regardless of caller ordering).
    std::vector<AbdAtom> abds;
    abds.reserve(problem.abducibles.size());
    for (const auto & a : problem.abducibles) {
        abds.push_back({a.atom, a.parsimony_cost, a.prior_ppm, a.provenance});
    }
    std::sort(abds.begin(), abds.end(),
              [](const AbdAtom & a, const AbdAtom & b) { return a.atom < b.atom; });

    std::vector<AbductionRule> rules = problem.rules;
    std::sort(rules.begin(), rules.end(),
              [](const AbductionRule & a, const AbductionRule & b) {
                  return a.id < b.id;
              });
    std::map<std::string, Provenance> rule_prov;
    for (const auto & r : rules) rule_prov[r.id] = r.provenance;

    std::set<std::string> base_facts;
    for (const auto & f : problem.known_facts) base_facts.insert(f);

    struct EnumState {
        const std::vector<AbdAtom> & abds;
        const std::vector<AbductionRule> & rules;
        const AbductionProblem & problem;
        const AbductionConfig & config;
        const std::set<std::string> & base_facts;
        const std::map<std::string, Provenance> & rule_prov;
        std::vector<AbdCandidate> candidates;
        std::vector<size_t> chosen;
        uint32_t subsets_examined = 0;
        uint32_t rejected_inconsistent = 0;
        bool stop = false;
        bool budget_hit = false;
        bool closure_budget_hit = false;
        bool first_found = false;
        std::string first_assumptions;

        EnumState(const std::vector<AbdAtom> & a,
                  const std::vector<AbductionRule> & r,
                  const AbductionProblem & p, const AbductionConfig & c,
                  const std::set<std::string> & bf,
                  const std::map<std::string, Provenance> & rp)
            : abds(a), rules(r), problem(p), config(c), base_facts(bf),
              rule_prov(rp) {
            (void)this->problem;
            (void)this->rule_prov;
        }

        bool build_closure(std::set<std::string> & facts,
                           std::vector<std::string> & fired_rules,
                           std::vector<Provenance> & fired_prov,
                           int64_t & rule_support) {
            std::map<std::string, Provenance> fired;
            uint32_t derivations = 0;
            bool changed = true;
            while (changed) {
                changed = false;
                for (const auto & rule : rules) {
                    bool all = true;
                    for (const auto & p : rule.premises) {
                        if (facts.find(p) == facts.end()) {
                            all = false;
                            break;
                        }
                    }
                    if (!all) continue;
                    if (fired.find(rule.id) == fired.end()) {
                        fired[rule.id] = rule.provenance;
                        if (derivations >= config.max_derivations) {
                            closure_budget_hit = true;
                            return false;
                        }
                        ++derivations;
                        rule_support = sat_add(rule_support, rule.strength_ppm);
                    }
                    if (facts.insert(rule.conclusion).second) changed = true;
                }
            }
            fired_rules.clear();
            fired_prov.clear();
            for (const auto & kv : fired) {
                fired_rules.push_back(kv.first);
                fired_prov.push_back(kv.second);
            }
            return true;
        }

        void process_subset() {
            if (subsets_examined >= config.max_search_nodes) {
                budget_hit = true;
                stop = true;
                return;
            }
            ++subsets_examined;
            std::set<std::string> facts = base_facts;
            AbductionExplanation ex;
            ex.assumption_count = static_cast<uint32_t>(chosen.size());
            ex.parsimony_cost = 0;
            ex.prior_support_ppm = 0;
            for (size_t idx : chosen) {
                facts.insert(abds[idx].atom);
                ex.assumptions.push_back(abds[idx].atom);
                ex.assumption_provenance.push_back(abds[idx].provenance);
                ex.parsimony_cost = sat_add(ex.parsimony_cost, abds[idx].cost);
                ex.prior_support_ppm =
                    sat_add(ex.prior_support_ppm, abds[idx].prior_ppm);
            }
            int64_t rule_support = 0;
            if (!build_closure(facts, ex.fired_rules, ex.fired_rule_provenance,
                               rule_support)) {
                stop = true;
                return;
            }
            ex.rule_support_ppm = rule_support;
            bool inconsistent = false;
            for (const auto & exn : problem.exclusions) {
                if (facts.find(exn.a) != facts.end() &&
                    facts.find(exn.b) != facts.end()) {
                    inconsistent = true;
                    break;
                }
            }
            if (inconsistent) {
                ++rejected_inconsistent;
                return;
            }
            for (const auto & obs : problem.observations) {
                if (facts.find(obs.atom) == facts.end()) return;
            }
            ex.closure.assign(facts.begin(), facts.end());
            std::string joined = join_commas(ex.assumptions);
            if (!first_found) {
                first_found = true;
                first_assumptions = joined;
            }
            AbdCandidate cand;
            cand.explanation = std::move(ex);
            cand.rank_key = abd_rank_key(cand.explanation);
            cand.assumptions_joined = joined;
            candidates.push_back(std::move(cand));
        }

        void choose(size_t start, size_t left) {
            if (stop) return;
            if (left == 0) {
                process_subset();
                return;
            }
            for (size_t i = start; i < abds.size(); ++i) {
                if (abds.size() - i < left) break;
                chosen.push_back(i);
                choose(i + 1, left - 1);
                chosen.pop_back();
                if (stop) return;
            }
        }
    };

    EnumState st(abds, rules, problem, config, base_facts, rule_prov);
    const size_t max_k = std::min<size_t>(config.max_assumptions, abds.size());
    for (size_t k = 0; k <= max_k && !st.stop; ++k) {
        st.choose(0, k);
    }

    result.subsets_examined = st.subsets_examined;
    result.rejected_inconsistent = st.rejected_inconsistent;
    result.consistent_candidates =
        static_cast<uint32_t>(st.candidates.size());

    std::sort(st.candidates.begin(), st.candidates.end(), abd_rank_less);

    bool ambiguous = false;
    if (st.candidates.size() >= 2) {
        ambiguous = st.candidates[0].rank_key == st.candidates[1].rank_key;
    }

    std::vector<std::string> top_tied_assumptions;
    if (ambiguous) {
        for (size_t i = 1; i < st.candidates.size(); ++i) {
            if (st.candidates[i].rank_key != st.candidates[0].rank_key) break;
            if (top_tied_assumptions.size() < 16u)
                top_tied_assumptions.push_back(
                    st.candidates[i].assumptions_joined);
        }
    }

    const size_t total_candidates = st.candidates.size();
    if (st.candidates.size() > config.max_explanations) {
        st.candidates.resize(config.max_explanations);
        result.notes.push_back("explanations-truncated-to-max_explanations");
    }
    result.explanations.reserve(st.candidates.size());
    for (const auto & c : st.candidates) result.explanations.push_back(c.explanation);

    if (st.budget_hit || st.closure_budget_hit) {
        result.status = Status::BudgetExhausted;
        result.best = -1;
        result.notes.push_back("bounded-search-budget-exhausted");
        result.certificate.claim = "search or derivation budget exhausted";
        result.certificate.witnesses.push_back(
            {"budget", "max_search_nodes", j_uint32(config.max_search_nodes),
             st.closure_budget_hit ? "derivation-budget" : "subset-budget"});
    } else if (total_candidates == 0) {
        result.status = Status::NoExplanation;
        result.best = -1;
        result.certificate.claim = "no consistent explanation covers observations";
        result.certificate.witnesses.push_back(
            {"no-explanation", "observations",
             j_uint32(static_cast<uint32_t>(problem.observations.size())),
             "inconsistent=" + j_uint32(result.rejected_inconsistent)});
    } else if (ambiguous && config.require_unique_best) {
        result.status = Status::Underdetermined;
        result.best = -1;
        result.certificate.claim =
            "underdetermined: multiple explanations share the best rank";
        result.certificate.witnesses.push_back(
            {"ambiguous-best", "rank_key", st.candidates[0].rank_key,
             "tied=" + j_uint32(static_cast<uint32_t>(
                 top_tied_assumptions.size() + 1u))});
        result.certificate.witnesses.push_back(
            {"ambiguous-explanation", "assumptions", st.candidates[0].assumptions_joined,
             "prior=" + j_int64(st.candidates[0].explanation.prior_support_ppm)});
        for (const auto & a : top_tied_assumptions) {
            result.certificate.witnesses.push_back(
                {"ambiguous-explanation", "assumptions", a, ""});
        }
    } else {
        result.status = Status::Ok;
        result.best = 0;
        if (ambiguous) {
            result.notes.push_back("ambiguity-present-but-unique-best-not-required");
            result.certificate.witnesses.push_back(
                {"ambiguous-best", "rank_key", st.candidates[0].rank_key,
                 "selected-lexicographic-by-config"});
        }
        const auto & chosen = result.explanations[0];
        result.certificate.claim =
            "unique best bounded explanation assumptions=[" +
            join_commas(chosen.assumptions) + "] covers " +
            j_uint32(static_cast<uint32_t>(problem.observations.size())) +
            " observation(s)";
        for (size_t i = 0; i < chosen.assumptions.size(); ++i) {
            std::string step = "assumption:" + chosen.assumptions[i];
            if (i < chosen.assumption_provenance.size()) {
                std::string tag = prov_tag(chosen.assumption_provenance[i]);
                if (!tag.empty()) step += ";" + tag;
            }
            result.certificate.steps.push_back(step);
        }
        for (size_t i = 0; i < chosen.fired_rules.size(); ++i) {
            std::string step = "rule:" + chosen.fired_rules[i];
            if (i < chosen.fired_rule_provenance.size()) {
                std::string tag = prov_tag(chosen.fired_rule_provenance[i]);
                if (!tag.empty()) step += ";" + tag;
            }
            if (i < 32u) result.certificate.steps.push_back(step);
        }
        for (const auto & obs : problem.observations) {
            std::string step = "observation-covered:" + obs.atom;
            if (!obs.provenance.empty())
                step += ";" + prov_tag(obs.provenance);
            result.certificate.steps.push_back(step);
        }
        result.certificate.witnesses.push_back(
            {"selected-explanation", "assumptions",
             join_commas(chosen.assumptions),
             "cost=" + j_int64(chosen.parsimony_cost) +
                 ";prior=" + j_int64(chosen.prior_support_ppm) +
                 ";rule=" + j_int64(chosen.rule_support_ppm)});
    }

    if (config.matched_control) {
        result.control.baseline_ran = true;
        result.control.baseline_would_accept = st.first_found;
        if (result.status == Status::Ok && result.best >= 0) {
            result.control.baseline_agrees =
                st.first_found &&
                st.first_assumptions ==
                    join_commas(result.explanations[static_cast<size_t>(result.best)].assumptions);
        } else if (result.status == Status::NoExplanation) {
            result.control.baseline_agrees = !st.first_found;
        } else {
            result.control.baseline_agrees = false;
        }
        std::string engine_sel = result.best >= 0
            ? join_commas(result.explanations[static_cast<size_t>(result.best)].assumptions)
            : std::string("<none>");
        result.control.detail =
            "naive_first_consistent=" + (st.first_found ? st.first_assumptions : std::string("<none>")) +
            ";engine_best=" + engine_sel;
    } else {
        result.control.baseline_ran = false;
        result.control.detail = "matched control disabled";
    }

    seal_receipt(result.receipt, canonical_abduction_result(result));
    return result;
}

std::string canonical_abduction_result(const AbductionResult & result) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "mode", j_escape("abduction"));
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    jf(out, first, "status", j_int32(static_cast<int32_t>(result.status)));
    jf(out, first, "status_reason", j_escape(status_reason(result.status)));
    jf(out, first, "input_sha256", j_escape(result.input_sha256));
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & e : result.explanations) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "assumptions", j_str_array(e.assumptions));
            std::string pv = "[";
            bool pf = true;
            for (const auto & p : e.assumption_provenance) {
                if (!pf) pv.push_back(',');
                pf = false;
                pv += j_provenance(p);
            }
            pv.push_back(']');
            jf(x, ff, "assumption_provenance", pv);
            jf(x, ff, "closure", j_str_array(e.closure));
            jf(x, ff, "fired_rules", j_str_array(e.fired_rules));
            std::string rp = "[";
            bool rf = true;
            for (const auto & p : e.fired_rule_provenance) {
                if (!rf) rp.push_back(',');
                rf = false;
                rp += j_provenance(p);
            }
            rp.push_back(']');
            jf(x, ff, "fired_rule_provenance", rp);
            jf(x, ff, "parsimony_cost", j_int64(e.parsimony_cost));
            jf(x, ff, "assumption_count", j_uint32(e.assumption_count));
            jf(x, ff, "prior_support_ppm", j_int64(e.prior_support_ppm));
            jf(x, ff, "rule_support_ppm", j_int64(e.rule_support_ppm));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "explanations", arr);
    }
    jf(out, first, "best", j_int32(result.best));
    jf(out, first, "certificate", j_certificate(result.certificate));
    jf(out, first, "control", j_control(result.control));
    jf(out, first, "subsets_examined", j_uint32(result.subsets_examined));
    jf(out, first, "consistent_candidates", j_uint32(result.consistent_candidates));
    jf(out, first, "rejected_inconsistent", j_uint32(result.rejected_inconsistent));
    jf(out, first, "notes", j_str_array(result.notes));
    out.push_back('}');
    return out;
}

bool verify_abduction_result(const AbductionResult & result) {
    const std::string canonical = canonical_abduction_result(result);
    return result.receipt.canonical_json == canonical &&
           result.receipt.sha256 == sha256_hex(canonical) &&
           verify_receipt(result.receipt);
}

// =============================================================================
// 2. Counterfactual / intervention
// =============================================================================

namespace {

Status counterfactual_validate(const CausalModel & model,
                               const std::vector<Intervention> & interventions,
                               std::string & why) {
    if (model.nodes.empty() || model.nodes.size() > kHardMaxCausalNodes) {
        why = "model node count out of bounds";
        return Status::InvalidArgument;
    }
    if (model.mechanisms.size() > kHardMaxCausalMechanisms) {
        why = "model mechanism count out of bounds";
        return Status::InvalidArgument;
    }
    if (interventions.size() > kHardMaxCausalNodes * 2u) {
        why = "too many interventions";
        return Status::InvalidArgument;
    }
    std::map<std::string, const CausalNode *> nodes;
    for (const auto & n : model.nodes) {
        if (n.name.empty()) {
            why = "empty node name";
            return Status::InvalidArgument;
        }
        if (!nodes.emplace(n.name, &n).second) {
            why = "duplicate node name";
            return Status::InvalidArgument;
        }
    }
    std::map<std::string, const CausalMechanism *> mechs;
    for (const auto & m : model.mechanisms) {
        if (m.target.empty() || nodes.find(m.target) == nodes.end()) {
            why = "mechanism target missing";
            return Status::InvalidArgument;
        }
        if (!mechs.emplace(m.target, &m).second) {
            why = "duplicate mechanism target";
            return Status::Inconsistent;
        }
        if (nodes[m.target]->exogenous) {
            why = "exogenous node also has mechanism";
            return Status::Inconsistent;
        }
        if (m.inputs.size() > kHardMaxCausalInputs) {
            why = "too many mechanism inputs";
            return Status::InvalidArgument;
        }
        switch (m.op) {
            case CausalOp::Constant:
                if (!m.inputs.empty()) {
                    why = "Constant takes zero inputs";
                    return Status::InvalidArgument;
                }
                break;
            case CausalOp::Copy:
                if (m.inputs.size() != 1u) {
                    why = "Copy takes one input";
                    return Status::InvalidArgument;
                }
                break;
            case CausalOp::Sum:
            case CausalOp::Product:
                if (m.inputs.empty()) {
                    why = "Sum/Product need at least one input";
                    return Status::InvalidArgument;
                }
                break;
            case CausalOp::Difference:
                if (m.inputs.size() != 2u) {
                    why = "Difference takes two inputs";
                    return Status::InvalidArgument;
                }
                break;
            case CausalOp::ThresholdGt:
                if (m.inputs.size() != 1u) {
                    why = "ThresholdGt takes one input";
                    return Status::InvalidArgument;
                }
                break;
            default:
                why = "unknown causal op";
                return Status::InvalidArgument;
        }
        std::set<std::string> seen_inputs;
        for (const auto & in : m.inputs) {
            if (in.empty() || nodes.find(in) == nodes.end()) {
                why = "mechanism input missing";
                return Status::InvalidArgument;
            }
            if (!seen_inputs.insert(in).second) {
                why = "duplicate mechanism input";
                return Status::InvalidArgument;
            }
        }
    }
    std::map<std::string, int64_t> do_vals;
    for (const auto & iv : interventions) {
        if (iv.variable.empty() || nodes.find(iv.variable) == nodes.end()) {
            why = "intervention variable missing";
            return Status::InvalidArgument;
        }
        auto it = do_vals.find(iv.variable);
        if (it != do_vals.end()) {
            if (it->second != iv.value) {
                why = "conflicting duplicate intervention";
                return Status::Inconsistent;
            }
        } else {
            do_vals[iv.variable] = iv.value;
        }
    }
    return Status::Ok;
}

std::string counterfactual_input_canonical(
    const CausalModel & model,
    const std::vector<Intervention> & interventions,
    const CounterfactualConfig & config) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    jf(out, first, "matched_control", j_bool(config.matched_control));
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & n : model.nodes) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "name", j_escape(n.name));
            jf(x, ff, "exogenous", j_bool(n.exogenous));
            jf(x, ff, "value", j_int64(n.value));
            jf(x, ff, "provenance", j_provenance(n.provenance));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "nodes", arr);
    }
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & m : model.mechanisms) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "target", j_escape(m.target));
            jf(x, ff, "op", j_escape(causal_op_name(m.op)));
            jf(x, ff, "inputs", j_str_array(m.inputs));
            jf(x, ff, "constant", j_int64(m.constant));
            jf(x, ff, "provenance", j_provenance(m.provenance));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "mechanisms", arr);
    }
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & iv : interventions) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "variable", j_escape(iv.variable));
            jf(x, ff, "value", j_int64(iv.value));
            jf(x, ff, "provenance", j_provenance(iv.provenance));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "interventions", arr);
    }
    out.push_back('}');
    return out;
}

struct CausalEval {
    bool ok = false;
    std::string error_kind;
    std::string error_subject;
    std::map<std::string, int64_t> values;
};

CausalEval evaluate_causal_model(
    const std::map<std::string, const CausalNode *> & nodes,
    const std::map<std::string, const CausalMechanism *> & mechs,
    const std::map<std::string, int64_t> & do_vals) {
    CausalEval out;
    std::map<std::string, int> state;
    std::vector<std::string> stack;
    for (const auto & kv : nodes) state[kv.first] = 0;

    std::function<bool(const std::string &)> dfs =
        [&](const std::string & name) -> bool {
        int & st = state[name];
        if (st == 2) return true;
        if (st == 1) {
            out.error_kind = "cycle";
            std::string path;
            auto it = std::find(stack.begin(), stack.end(), name);
            if (it != stack.end()) {
                for (auto cur = it; cur != stack.end(); ++cur) {
                    path += *cur;
                    path += "->";
                }
            }
            path += name;
            out.error_subject = path;
            return false;
        }
        st = 1;
        stack.push_back(name);
        int64_t value = 0;
        auto dit = do_vals.find(name);
        if (dit != do_vals.end()) {
            value = dit->second;
        } else {
            const CausalNode * node = nodes.at(name);
            if (node->exogenous) {
                value = node->value;
            } else {
                auto mit = mechs.find(name);
                if (mit == mechs.end()) {
                    out.error_kind = "missing-mechanism";
                    out.error_subject = name;
                    return false;
                }
                const CausalMechanism & m = *mit->second;
                std::vector<int64_t> in_vals;
                in_vals.reserve(m.inputs.size());
                for (const auto & in : m.inputs) {
                    if (!dfs(in)) return false;
                    in_vals.push_back(out.values[in]);
                }
                switch (m.op) {
                    case CausalOp::Constant:
                        value = m.constant;
                        break;
                    case CausalOp::Copy:
                        value = in_vals[0];
                        break;
                    case CausalOp::Sum: {
                        int64_t sum = 0;
                        for (int64_t v : in_vals) sum = sat_add(sum, v);
                        value = sum;
                        break;
                    }
                    case CausalOp::Product: {
                        int64_t prod = 1;
                        for (int64_t v : in_vals) prod = sat_mul(prod, v);
                        value = prod;
                        break;
                    }
                    case CausalOp::Difference:
                        value = sat_sub(in_vals[0], in_vals[1]);
                        break;
                    case CausalOp::ThresholdGt:
                        value = in_vals[0] > m.constant ? 1 : 0;
                        break;
                    default:
                        out.error_kind = "unknown-op";
                        out.error_subject = name;
                        return false;
                }
            }
        }
        out.values[name] = value;
        stack.pop_back();
        st = 2;
        return true;
    };

    for (const auto & kv : nodes) {
        if (!dfs(kv.first)) return out;
    }
    out.ok = true;
    return out;
}

} // namespace

CounterfactualResult evaluate_counterfactual(
    const CausalModel & model, const std::vector<Intervention> & interventions,
    const CounterfactualConfig & config) {
    CounterfactualResult result;
    result.input_sha256 =
        sha256_hex(counterfactual_input_canonical(model, interventions, config));
    result.certificate.mode = "counterfactual";
    result.certificate.scope = "deterministic-structural-causal-model";
    result.certificate.finite_domain_only = true;
    result.certificate.unbounded_claim = false;
    result.control.enabled = config.matched_control;
    result.control.baseline_name = "local-override-no-propagation";

    std::string why;
    Status vstatus = counterfactual_validate(model, interventions, why);
    if (vstatus != Status::Ok) {
        result.status = vstatus;
        result.certificate.claim = std::string("invalid/inconsistent model: ") + why;
        result.certificate.witnesses.push_back(
            {"validation", vstatus == Status::Inconsistent ? "inconsistent" : "invalid-argument",
             why, ""});
        result.control.baseline_ran = false;
        result.control.detail = "invalid/inconsistent model; baseline not run";
        seal_receipt(result.receipt, canonical_counterfactual_result(result));
        return result;
    }
    if (!config.expected_input_sha256.empty() &&
        config.expected_input_sha256 != result.input_sha256) {
        result.status = Status::Tampered;
        result.certificate.claim = "input digest mismatch; tamper guard refused";
        result.certificate.witnesses.push_back(
            {"tamper", "input_sha256", result.input_sha256,
             "expected=" + config.expected_input_sha256});
        result.control.baseline_ran = false;
        result.control.detail = "tampered input; baseline not run";
        seal_receipt(result.receipt, canonical_counterfactual_result(result));
        return result;
    }

    std::map<std::string, const CausalNode *> nodes;
    for (const auto & n : model.nodes) nodes[n.name] = &n;
    std::map<std::string, const CausalMechanism *> mechs;
    for (const auto & m : model.mechanisms) mechs[m.target] = &m;
    std::map<std::string, int64_t> do_vals;
    std::map<std::string, Provenance> do_prov;
    for (const auto & iv : interventions) {
        do_vals[iv.variable] = iv.value;
        do_prov[iv.variable] = iv.provenance;
    }
    uint32_t removed = 0;
    for (const auto & kv : do_vals) {
        auto mit = mechs.find(kv.first);
        if (mit != mechs.end())
            removed += static_cast<uint32_t>(mit->second->inputs.size());
    }
    result.incoming_edges_removed = removed;

    const CausalEval factual = evaluate_causal_model(nodes, mechs, {});
    const CausalEval counterfactual =
        evaluate_causal_model(nodes, mechs, do_vals);

    if (!factual.ok) {
        result.status = Status::Unidentifiable;
        result.certificate.claim =
            "factual model unidentifiable: " + factual.error_kind;
        result.certificate.witnesses.push_back(
            {"unidentifiable", factual.error_kind, factual.error_subject,
             "factual-evaluation"});
        if (config.matched_control) {
            result.control.baseline_ran = false;
            result.control.detail = "factual model unidentifiable";
        }
        seal_receipt(result.receipt, canonical_counterfactual_result(result));
        return result;
    }
    if (!counterfactual.ok) {
        result.status = Status::Unidentifiable;
        result.certificate.claim =
            "counterfactual model unidentifiable: " + counterfactual.error_kind;
        result.certificate.witnesses.push_back(
            {"unidentifiable", counterfactual.error_kind,
             counterfactual.error_subject, "counterfactual-evaluation"});
    } else {
        result.status = Status::Ok;
        for (const auto & kv : nodes) {
            const std::string & name = kv.first;
            int64_t fv = factual.values.at(name);
            int64_t cv = counterfactual.values.at(name);
            CausalValue val;
            val.variable = name;
            val.factual = fv;
            val.counterfactual = cv;
            auto mit = mechs.find(name);
            if (mit != mechs.end()) val.provenance = mit->second->provenance;
            else val.provenance = kv.second->provenance;
            result.values.push_back(val);
            if (fv != cv) {
                Witness w;
                w.kind = "change";
                w.key = name;
                w.value = "factual=" + j_int64(fv) +
                          ";counterfactual=" + j_int64(cv);
                w.note = prov_tag(val.provenance);
                if (do_vals.find(name) != do_vals.end())
                    w.note += (w.note.empty() ? "" : ";") + std::string("intervened");
                result.changes.push_back(w);
            }
        }
        std::vector<std::string> do_desc;
        for (const auto & kv : do_vals) {
            do_desc.push_back(kv.first + "=" + j_int64(kv.second));
            uint32_t r = 0;
            auto mit = mechs.find(kv.first);
            if (mit != mechs.end())
                r = static_cast<uint32_t>(mit->second->inputs.size());
            result.certificate.steps.push_back(
                "do:" + kv.first + "=" + j_int64(kv.second) +
                ";incoming_edges_removed=" + j_uint32(r));
            Witness w;
            w.kind = "intervention";
            w.key = kv.first;
            w.value = j_int64(kv.second);
            auto pit = do_prov.find(kv.first);
            if (pit != do_prov.end()) w.note = prov_tag(pit->second);
            result.certificate.witnesses.push_back(w);
        }
        result.certificate.claim =
            "under do(" + join_commas(do_desc) + ") " +
            j_uint32(static_cast<uint32_t>(result.changes.size())) +
            " variable(s) changed";
        for (const auto & kv : result.values) {
            result.certificate.steps.push_back(
                "eval:" + kv.variable + ";factual=" + j_int64(kv.factual) +
                ";counterfactual=" + j_int64(kv.counterfactual));
        }
        for (const auto & w : result.changes)
            result.certificate.witnesses.push_back(w);

        if (config.matched_control) {
            std::map<std::string, int64_t> baseline_changes;
            for (const auto & kv : nodes) {
                int64_t fv = factual.values.at(kv.first);
                int64_t bv = fv;
                auto dit = do_vals.find(kv.first);
                if (dit != do_vals.end()) bv = dit->second;
                if (bv != fv) baseline_changes[kv.first] = bv;
            }
            std::map<std::string, int64_t> engine_changes;
            for (const auto & v : result.values)
                if (v.factual != v.counterfactual)
                    engine_changes[v.variable] = v.counterfactual;
            result.control.baseline_ran = true;
            result.control.baseline_would_accept = true;
            result.control.baseline_agrees =
                baseline_changes == engine_changes;
            result.control.detail =
                "naive_local_changes=" +
                j_uint32(static_cast<uint32_t>(baseline_changes.size())) +
                ";engine_changes=" +
                j_uint32(static_cast<uint32_t>(engine_changes.size()));
        } else {
            result.control.baseline_ran = false;
            result.control.detail = "matched control disabled";
        }
        seal_receipt(result.receipt, canonical_counterfactual_result(result));
        return result;
    }

    // Unidentifiable counterfactual path.
    if (config.matched_control) {
        result.control.baseline_ran = true;
        result.control.baseline_would_accept = false;
        result.control.baseline_agrees = false;
        result.control.detail = "engine unidentifiable; baseline factual-only";
    }
    seal_receipt(result.receipt, canonical_counterfactual_result(result));
    return result;
}

std::string canonical_counterfactual_result(const CounterfactualResult & result) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "mode", j_escape("counterfactual"));
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    jf(out, first, "status", j_int32(static_cast<int32_t>(result.status)));
    jf(out, first, "status_reason", j_escape(status_reason(result.status)));
    jf(out, first, "input_sha256", j_escape(result.input_sha256));
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & v : result.values) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "variable", j_escape(v.variable));
            jf(x, ff, "factual", j_int64(v.factual));
            jf(x, ff, "counterfactual", j_int64(v.counterfactual));
            jf(x, ff, "provenance", j_provenance(v.provenance));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "values", arr);
    }
    jf(out, first, "changes", j_witness_array(result.changes));
    jf(out, first, "incoming_edges_removed", j_uint32(result.incoming_edges_removed));
    jf(out, first, "certificate", j_certificate(result.certificate));
    jf(out, first, "control", j_control(result.control));
    jf(out, first, "notes", j_str_array(result.notes));
    out.push_back('}');
    return out;
}

bool verify_counterfactual_result(const CounterfactualResult & result) {
    const std::string canonical = canonical_counterfactual_result(result);
    return result.receipt.canonical_json == canonical &&
           result.receipt.sha256 == sha256_hex(canonical) &&
           verify_receipt(result.receipt);
}

// =============================================================================
// 3. Analogy / structure mapping
// =============================================================================

namespace {

struct AN { std::string id; std::string type; Provenance prov; };
struct AE { std::string from; std::string to; std::string rel; Provenance prov; };

bool analogy_validate_graph(const AnalogyGraph & g, std::string & why) {
    if (g.nodes.size() > kHardMaxAnalogyNodes ||
        g.edges.size() > kHardMaxAnalogyEdges) {
        why = "graph exceeds hard bounds";
        return false;
    }
    std::set<std::string> ids;
    for (const auto & n : g.nodes) {
        if (n.id.empty() || n.type.empty()) {
            why = "empty node id or type";
            return false;
        }
        if (!ids.insert(n.id).second) {
            why = "duplicate node id";
            return false;
        }
    }
    std::set<std::string> edge_keys;
    for (const auto & e : g.edges) {
        if (e.from.empty() || e.to.empty() || e.relation.empty()) {
            why = "empty edge endpoint or relation";
            return false;
        }
        if (ids.find(e.from) == ids.end() || ids.find(e.to) == ids.end()) {
            why = "edge references missing node";
            return false;
        }
        std::string key = e.from + "\x1f" + e.to + "\x1f" + e.relation;
        if (!edge_keys.insert(key).second) {
            why = "duplicate edge";
            return false;
        }
    }
    return true;
}

std::string analogy_input_canonical(const AnalogyGraph & source,
                                    const AnalogyGraph & target,
                                    const AnalogyConfig & c) {
    auto graph_json = [](const AnalogyGraph & g) {
        std::string out = "{";
        bool first = true;
        std::string nodes = "[";
        bool nf = true;
        for (const auto & n : g.nodes) {
            if (!nf) nodes.push_back(',');
            nf = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "id", j_escape(n.id));
            jf(x, ff, "type", j_escape(n.type));
            jf(x, ff, "provenance", j_provenance(n.provenance));
            x.push_back('}');
            nodes += x;
        }
        nodes.push_back(']');
        jf(out, first, "nodes", nodes);
        std::string edges = "[";
        bool ef = true;
        for (const auto & e : g.edges) {
            if (!ef) edges.push_back(',');
            ef = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "from", j_escape(e.from));
            jf(x, ff, "to", j_escape(e.to));
            jf(x, ff, "relation", j_escape(e.relation));
            jf(x, ff, "provenance", j_provenance(e.provenance));
            x.push_back('}');
            edges += x;
        }
        edges.push_back(']');
        jf(out, first, "edges", edges);
        out.push_back('}');
        return out;
    };
    std::string out = "{";
    bool first = true;
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    jf(out, first, "source", graph_json(source));
    jf(out, first, "target", graph_json(target));
    jf(out, first, "max_candidates", j_uint32(c.max_candidates));
    jf(out, first, "min_preserved_edges", j_uint32(c.min_preserved_edges));
    jf(out, first, "min_similarity_ppm", j_int64(c.min_similarity_ppm));
    jf(out, first, "max_relation_conflicts", j_uint32(c.max_relation_conflicts));
    jf(out, first, "matched_control", j_bool(c.matched_control));
    out.push_back('}');
    return out;
}

int cmp_pairs(const std::vector<MappingPair> & a,
              const std::vector<MappingPair> & b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i].source != b[i].source)
            return a[i].source < b[i].source ? -1 : 1;
        if (a[i].target != b[i].target)
            return a[i].target < b[i].target ? -1 : 1;
    }
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    return 0;
}

// Strict "better" ordering: true when a ranks before b.
bool analogy_better(const AnalogyMapping & a, const AnalogyMapping & b) {
    if (a.similarity_ppm != b.similarity_ppm)
        return a.similarity_ppm > b.similarity_ppm;
    if (a.preserved_edges != b.preserved_edges)
        return a.preserved_edges > b.preserved_edges;
    if (a.relation_conflicts != b.relation_conflicts)
        return a.relation_conflicts < b.relation_conflicts;
    if (a.unmatched_source_edges != b.unmatched_source_edges)
        return a.unmatched_source_edges < b.unmatched_source_edges;
    if (a.unmatched_target_edges != b.unmatched_target_edges)
        return a.unmatched_target_edges < b.unmatched_target_edges;
    return cmp_pairs(a.pairs, b.pairs) < 0;
}

bool analogy_gate(const AnalogyMapping & m, const AnalogyConfig & c,
                  std::string & reason) {
    if (m.preserved_edges < c.min_preserved_edges) {
        reason = "preserved-edges-below-min";
        return false;
    }
    if (m.similarity_ppm < c.min_similarity_ppm) {
        reason = "similarity-below-min";
        return false;
    }
    if (m.relation_conflicts > c.max_relation_conflicts) {
        reason = "relation-conflicts-above-max";
        return false;
    }
    return true;
}

AnalogyMapping analogy_score_mapping(
    const std::map<std::string, std::string> & assign,
    const std::vector<AE> & source_edges,
    const std::vector<AE> & target_edges,
    const std::map<std::pair<std::string, std::string>,
                   std::vector<const AE *>> & target_by_pair,
    const std::map<std::string, std::string> & inv) {
    AnalogyMapping m;
    for (const auto & kv : assign) m.pairs.push_back({kv.first, kv.second});
    std::sort(m.pairs.begin(), m.pairs.end(),
              [](const MappingPair & a, const MappingPair & b) {
                  return a.source < b.source;
              });

    for (const auto & e : source_edges) {
        auto fit = assign.find(e.from);
        auto tit = assign.find(e.to);
        if (fit == assign.end() || tit == assign.end()) continue;
        std::pair<std::string, std::string> key{fit->second, tit->second};
        auto it = target_by_pair.find(key);
        bool exact = false;
        std::set<std::string> other_rels;
        if (it != target_by_pair.end()) {
            for (const AE * te : it->second) {
                if (te->rel == e.rel) exact = true;
                else other_rels.insert(te->rel);
            }
        }
        if (exact) {
            ++m.preserved_edges;
        } else if (it != target_by_pair.end() && !it->second.empty()) {
            ++m.relation_conflicts;
            Witness w;
            w.kind = "relation-conflict";
            w.key = e.from + "->" + e.to + ":" + e.rel;
            w.value = "target_relations=" + join_commas(
                std::vector<std::string>(other_rels.begin(), other_rels.end()));
            w.note = "mapped=" + fit->second + "->" + tit->second;
            std::string pt = prov_tag(e.prov);
            if (!pt.empty()) w.note += ";" + pt;
            m.conflicts.push_back(w);
        } else {
            ++m.unmatched_source_edges;
            Witness w;
            w.kind = "missing-edge";
            w.key = e.from + "->" + e.to + ":" + e.rel;
            w.value = "no-target-edge";
            w.note = "mapped=" + fit->second + "->" + tit->second;
            std::string pt = prov_tag(e.prov);
            if (!pt.empty()) w.note += ";" + pt;
            m.conflicts.push_back(w);
        }
    }

    for (const auto & te : target_edges) {
        auto fit = inv.find(te.from);
        auto tit = inv.find(te.to);
        if (fit == inv.end() || tit == inv.end()) continue;
        // Look up whether the corresponding source edge exists.
        bool exists = false;
        for (const auto & se : source_edges) {
            if (se.from == fit->second && se.to == tit->second &&
                se.rel == te.rel) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            ++m.unmatched_target_edges;
            Witness w;
            w.kind = "unmatched-target-edge";
            w.key = te.from + "->" + te.to + ":" + te.rel;
            w.value = "not-in-source";
            w.note = "mapped-back=" + fit->second + "->" + tit->second;
            std::string pt = prov_tag(te.prov);
            if (!pt.empty()) w.note += ";" + pt;
            m.conflicts.push_back(w);
        }
    }

    const uint32_t denom = m.preserved_edges + m.unmatched_source_edges +
                           m.relation_conflicts;
    m.similarity_ppm = denom == 0
        ? 0
        : (static_cast<int64_t>(m.preserved_edges) * 1000000) /
              static_cast<int64_t>(denom);
    return m;
}

bool greedy_type_mapping(const std::vector<AN> & src,
                         const std::vector<AN> & tgt,
                         std::map<std::string, std::string> & assign) {
    std::set<std::string> used;
    for (const auto & sn : src) {
        bool found = false;
        for (const auto & tn : tgt) {
            if (tn.type != sn.type) continue;
            if (used.find(tn.id) != used.end()) continue;
            used.insert(tn.id);
            assign[sn.id] = tn.id;
            found = true;
            break;
        }
        if (!found) return false;
    }
    return true;
}

} // namespace

AnalogyResult evaluate_analogy(const AnalogyGraph & source,
                               const AnalogyGraph & target,
                               const AnalogyConfig & config) {
    AnalogyResult result;
    result.input_sha256 = sha256_hex(analogy_input_canonical(source, target, config));
    result.certificate.mode = "analogy";
    result.certificate.scope = "finite-typed-graph-mapping-candidates";
    result.certificate.finite_domain_only = true;
    result.certificate.unbounded_claim = false;
    result.control.enabled = config.matched_control;
    result.control.baseline_name = "type-only-greedy-mapping-ignores-edges";

    std::string why;
    bool valid = true;
    if (!analogy_validate_graph(source, why)) valid = false;
    if (valid && !analogy_validate_graph(target, why)) valid = false;
    if (valid) {
        if (config.max_candidates < 1 ||
            config.max_candidates > kHardMaxAnalogyCandidates) {
            why = "max_candidates out of bounds";
            valid = false;
        } else if (config.min_preserved_edges > kHardMaxAnalogyEdges) {
            why = "min_preserved_edges out of bounds";
            valid = false;
        } else if (config.min_similarity_ppm < 0 ||
                   config.min_similarity_ppm > 1000000) {
            why = "min_similarity_ppm out of bounds";
            valid = false;
        } else if (config.max_relation_conflicts > kHardMaxAnalogyEdges) {
            why = "max_relation_conflicts out of bounds";
            valid = false;
        }
    }
    if (!valid) {
        result.status = Status::InvalidArgument;
        result.certificate.claim = std::string("invalid input: ") + why;
        result.certificate.witnesses.push_back(
            {"validation", "invalid-argument", why, ""});
        result.control.baseline_ran = false;
        result.control.detail = "invalid input; baseline not run";
        seal_receipt(result.receipt, canonical_analogy_result(result));
        return result;
    }
    if (!config.expected_input_sha256.empty() &&
        config.expected_input_sha256 != result.input_sha256) {
        result.status = Status::Tampered;
        result.certificate.claim = "input digest mismatch; tamper guard refused";
        result.certificate.witnesses.push_back(
            {"tamper", "input_sha256", result.input_sha256,
             "expected=" + config.expected_input_sha256});
        result.control.baseline_ran = false;
        result.control.detail = "tampered input; baseline not run";
        seal_receipt(result.receipt, canonical_analogy_result(result));
        return result;
    }

    std::vector<AN> src, tgt;
    for (const auto & n : source.nodes) src.push_back({n.id, n.type, n.provenance});
    for (const auto & n : target.nodes) tgt.push_back({n.id, n.type, n.provenance});
    std::sort(src.begin(), src.end(), [](const AN & a, const AN & b) { return a.id < b.id; });
    std::sort(tgt.begin(), tgt.end(), [](const AN & a, const AN & b) { return a.id < b.id; });
    std::vector<AE> sedges, tedges;
    for (const auto & e : source.edges) sedges.push_back({e.from, e.to, e.relation, e.provenance});
    for (const auto & e : target.edges) tedges.push_back({e.from, e.to, e.relation, e.provenance});
    auto edge_less = [](const AE & a, const AE & b) {
        if (a.from != b.from) return a.from < b.from;
        if (a.to != b.to) return a.to < b.to;
        return a.rel < b.rel;
    };
    std::sort(sedges.begin(), sedges.end(), edge_less);
    std::sort(tedges.begin(), tedges.end(), edge_less);
    std::map<std::pair<std::string, std::string>, std::vector<const AE *>> target_by_pair;
    for (const auto & e : tedges) target_by_pair[{e.from, e.to}].push_back(&e);

    auto finish_control = [&](bool engine_accepted_known,
                              const std::map<std::string, std::string> * engine_assign) {
        if (!config.matched_control) {
            result.control.baseline_ran = false;
            result.control.detail = "matched control disabled";
            return;
        }
        std::map<std::string, std::string> naive_assign;
        bool generic_complete = !src.empty() && src.size() <= tgt.size();
        bool naive_ran = false;
        bool naive_accepted = false;
        AnalogyMapping naive_mapping;
        if (generic_complete) {
            naive_ran = greedy_type_mapping(src, tgt, naive_assign);
            if (naive_ran) {
                std::map<std::string, std::string> inv;
                for (const auto & kv : naive_assign) inv[kv.second] = kv.first;
                naive_mapping = analogy_score_mapping(
                    naive_assign, sedges, tedges, target_by_pair, inv);
                std::string r;
                naive_accepted = analogy_gate(naive_mapping, config, r);
            }
        }
        result.control.baseline_ran = true;
        result.control.baseline_would_accept = naive_accepted;
        bool engine_accepted = engine_accepted_known;
        bool naive_agrees = false;
        if (!engine_accepted && !naive_accepted) naive_agrees = true;
        if (engine_accepted && naive_accepted && engine_assign != nullptr) {
            naive_agrees = (naive_assign == *engine_assign);
        }
        result.control.baseline_agrees = naive_agrees;
        result.control.detail =
            std::string("naive_complete=") + (naive_ran ? "1" : "0") +
            ";naive_accepted=" + (naive_accepted ? "1" : "0") +
            ";naive_similarity_ppm=" +
            (naive_ran ? std::to_string(naive_mapping.similarity_ppm) : std::string("-")) +
            ";engine_accepted=" + (engine_accepted ? "1" : "0");
    };

    if (source.nodes.empty() || target.nodes.empty() ||
        source.nodes.size() > target.nodes.size()) {
        result.status = Status::InsufficientEvidence;
        result.certificate.claim =
            "rejected: graphs lack comparable typed node structure";
        result.certificate.witnesses.push_back(
            {"insufficient-structure", "node-counts",
             "source=" + j_uint32(static_cast<uint32_t>(source.nodes.size())) +
                 ";target=" +
                 j_uint32(static_cast<uint32_t>(target.nodes.size())),
             "source and target must be non-empty and source<=target"});
        finish_control(false, nullptr);
        seal_receipt(result.receipt, canonical_analogy_result(result));
        return result;
    }

    // Candidate target lists per source node (type-compatible only).
    std::map<std::string, std::vector<std::string>> cands;
    const AN * first_unmatched_type = nullptr;
    for (const auto & sn : src) {
        for (const auto & tn : tgt) {
            if (tn.type == sn.type) cands[sn.id].push_back(tn.id);
        }
        if (cands[sn.id].empty() && first_unmatched_type == nullptr)
            first_unmatched_type = &sn;
    }
    if (first_unmatched_type != nullptr) {
        result.status = Status::InsufficientEvidence;
        result.certificate.claim =
            "rejected: source node type has no target candidate";
        result.certificate.witnesses.push_back(
            {"type-mismatch", first_unmatched_type->id,
             "type=" + first_unmatched_type->type, "no-target-node-of-type"});
        finish_control(false, nullptr);
        seal_receipt(result.receipt, canonical_analogy_result(result));
        return result;
    }

    std::vector<AnalogyMapping> top;
    uint32_t total_mappings = 0;
    std::map<std::string, std::string> assign;
    std::set<std::string> used;

    std::function<void(size_t)> bt = [&](size_t idx) {
        if (idx == src.size()) {
            ++total_mappings;
            std::map<std::string, std::string> inv;
            for (const auto & kv : assign) inv[kv.second] = kv.first;
            AnalogyMapping m = analogy_score_mapping(
                assign, sedges, tedges, target_by_pair, inv);
            if (top.size() < config.max_candidates ||
                analogy_better(m, top.back())) {
                auto pos = std::lower_bound(
                    top.begin(), top.end(), m,
                    [](const AnalogyMapping & a, const AnalogyMapping & b) {
                        return analogy_better(a, b);
                    });
                top.insert(pos, std::move(m));
                if (top.size() > config.max_candidates) top.pop_back();
            }
            return;
        }
        const std::string & sid = src[idx].id;
        for (const auto & tid : cands[sid]) {
            if (used.find(tid) != used.end()) continue;
            used.insert(tid);
            assign[sid] = tid;
            bt(idx + 1);
            assign.erase(sid);
            used.erase(tid);
        }
    };
    bt(0);
    result.mappings_enumerated = total_mappings;
    result.candidates = top;
    if (total_mappings > top.size())
        result.notes.push_back("candidate-mappings-truncated-to-max_candidates");

    if (total_mappings == 0 || result.candidates.empty()) {
        result.status = Status::InsufficientEvidence;
        result.certificate.claim =
            "rejected: no complete type-compatible injective mapping";
        result.certificate.witnesses.push_back(
            {"no-mapping", "mappings_enumerated", "0",
             "typing prevents complete injection"});
        finish_control(false, nullptr);
        seal_receipt(result.receipt, canonical_analogy_result(result));
        return result;
    }

    const AnalogyMapping & top_map = result.candidates[0];
    std::string gate_reason;
    if (analogy_gate(top_map, config, gate_reason)) {
        result.status = Status::Ok;
        result.best = 0;
        result.certificate.claim =
            "structure mapping accepted: " +
            j_uint32(static_cast<uint32_t>(top_map.pairs.size())) +
            " pairs; preserved=" + j_uint32(top_map.preserved_edges) +
            "; similarity_ppm=" + j_int64(top_map.similarity_ppm);
        for (const auto & p : top_map.pairs) {
            std::string step = "map:" + p.source + "->" + p.target;
            auto sit = std::find_if(src.begin(), src.end(),
                                    [&](const AN & n) { return n.id == p.source; });
            if (sit != src.end()) {
                step += ";type=" + sit->type;
                std::string pt = prov_tag(sit->prov);
                if (!pt.empty()) step += ";" + pt;
            }
            result.certificate.steps.push_back(step);
        }
        result.certificate.steps.push_back(
            "edge-constraints:preserved=" + j_uint32(top_map.preserved_edges) +
            ";unmatched_source=" + j_uint32(top_map.unmatched_source_edges) +
            ";relation_conflicts=" + j_uint32(top_map.relation_conflicts) +
            ";unmatched_target=" + j_uint32(top_map.unmatched_target_edges));
        result.certificate.witnesses.push_back(
            {"mapping-score", "top-mapping",
             "similarity_ppm=" + j_int64(top_map.similarity_ppm) +
                 ";preserved=" + j_uint32(top_map.preserved_edges) +
                 ";unmatched_source=" + j_uint32(top_map.unmatched_source_edges) +
                 ";relation_conflicts=" + j_uint32(top_map.relation_conflicts) +
                 ";unmatched_target=" + j_uint32(top_map.unmatched_target_edges),
             "mappings_enumerated=" + j_uint32(total_mappings)});
        for (const auto & w : top_map.conflicts)
            result.certificate.witnesses.push_back(w);
        std::map<std::string, std::string> accepted_assign;
        for (const auto & p : top_map.pairs) accepted_assign[p.source] = p.target;
        finish_control(true, &accepted_assign);
    } else {
        result.status = Status::InsufficientEvidence;
        result.best = -1;
        result.certificate.claim =
            "rejected: top mapping failed structural evidence gate (" + gate_reason + ")";
        result.certificate.witnesses.push_back(
            {"gate-reject", "top-mapping",
             "similarity_ppm=" + j_int64(top_map.similarity_ppm) +
                 ";preserved=" + j_uint32(top_map.preserved_edges) +
                 ";unmatched_source=" + j_uint32(top_map.unmatched_source_edges) +
                 ";relation_conflicts=" + j_uint32(top_map.relation_conflicts) +
                 ";unmatched_target=" + j_uint32(top_map.unmatched_target_edges),
             gate_reason + ";mappings_enumerated=" + j_uint32(total_mappings)});
        std::map<std::string, std::string> best_assign;
        for (const auto & p : top_map.pairs) best_assign[p.source] = p.target;
        finish_control(false, nullptr);
        (void)best_assign;
    }

    seal_receipt(result.receipt, canonical_analogy_result(result));
    return result;
}

std::string canonical_analogy_result(const AnalogyResult & result) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "mode", j_escape("analogy"));
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    jf(out, first, "status", j_int32(static_cast<int32_t>(result.status)));
    jf(out, first, "status_reason", j_escape(status_reason(result.status)));
    jf(out, first, "input_sha256", j_escape(result.input_sha256));
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & m : result.candidates) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            std::string pairs = "[";
            bool pf = true;
            for (const auto & p : m.pairs) {
                if (!pf) pairs.push_back(',');
                pf = false;
                std::string y = "{"; bool yf = true;
                jf(y, yf, "source", j_escape(p.source));
                jf(y, yf, "target", j_escape(p.target));
                y.push_back('}');
                pairs += y;
            }
            pairs.push_back(']');
            jf(x, ff, "pairs", pairs);
            jf(x, ff, "similarity_ppm", j_int64(m.similarity_ppm));
            jf(x, ff, "preserved_edges", j_uint32(m.preserved_edges));
            jf(x, ff, "unmatched_source_edges", j_uint32(m.unmatched_source_edges));
            jf(x, ff, "relation_conflicts", j_uint32(m.relation_conflicts));
            jf(x, ff, "unmatched_target_edges", j_uint32(m.unmatched_target_edges));
            jf(x, ff, "conflicts", j_witness_array(m.conflicts));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "candidates", arr);
    }
    jf(out, first, "best", j_int32(result.best));
    jf(out, first, "mappings_enumerated", j_uint32(result.mappings_enumerated));
    jf(out, first, "certificate", j_certificate(result.certificate));
    jf(out, first, "control", j_control(result.control));
    jf(out, first, "notes", j_str_array(result.notes));
    out.push_back('}');
    return out;
}

bool verify_analogy_result(const AnalogyResult & result) {
    const std::string canonical = canonical_analogy_result(result);
    return result.receipt.canonical_json == canonical &&
           result.receipt.sha256 == sha256_hex(canonical) &&
           verify_receipt(result.receipt);
}

// =============================================================================
// Shared literal-support helpers (defeasible + temporal)
// =============================================================================

namespace {

struct LitLess {
    bool operator()(const Literal & a, const Literal & b) const {
        if (a.atom != b.atom) return a.atom < b.atom;
        return a.negated < b.negated;
    }
};

struct AtomSupport {
    std::vector<std::pair<int32_t, std::string>> pos;
    std::vector<std::pair<int32_t, std::string>> neg;
};

void add_support(AtomSupport & as, bool negated, int32_t priority,
                 const std::string & id) {
    auto & vec = negated ? as.neg : as.pos;
    vec.push_back({priority, id});
}

int32_t max_priority(const std::vector<std::pair<int32_t, std::string>> & vec) {
    int32_t best = INT32_MIN;
    for (const auto & p : vec) {
        if (p.first > best) best = p.first;
    }
    return best;
}

std::vector<std::string> ids_at_priority(
    const std::vector<std::pair<int32_t, std::string>> & vec, int32_t priority) {
    std::vector<std::string> ids;
    for (const auto & p : vec)
        if (p.first == priority) ids.push_back(p.second);
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::string state_key(const std::set<Literal, LitLess> & state) {
    std::vector<std::string> keys;
    for (const auto & l : state) keys.push_back(literal_key(l));
    std::sort(keys.begin(), keys.end());
    return join_commas(keys);
}

DefeasibleConclusion make_conclusion(
    const Literal & literal, int32_t priority,
    const std::vector<std::string> & ids,
    const std::map<std::string, Provenance> & prov_by_id) {
    DefeasibleConclusion c;
    c.literal = literal;
    c.priority = priority;
    c.support_ids = ids;
    for (const auto & id : ids) {
        auto it = prov_by_id.find(id);
        c.support_provenance.push_back(
            it == prov_by_id.end() ? Provenance{} : it->second);
    }
    return c;
}

std::string conflict_ids_note(
    const std::vector<std::pair<int32_t, std::string>> & pos,
    const std::vector<std::pair<int32_t, std::string>> & neg) {
    std::vector<std::string> pids, nids;
    for (const auto & p : pos) pids.push_back(p.second);
    for (const auto & p : neg) nids.push_back(p.second);
    std::sort(pids.begin(), pids.end());
    std::sort(nids.begin(), nids.end());
    return "pos=[" + join_commas(pids) + "];neg=[" + join_commas(nids) + "]";
}

// =============================================================================
// 4. Defeasible reasoning
// =============================================================================

bool defeasible_validate(const DefeasibleProblem & problem,
                         const DefeasibleConfig & config, std::string & why) {
    if (config.max_rounds < 1 ||
        config.max_rounds > kHardMaxDefeasibleRounds) {
        why = "max_rounds out of bounds";
        return false;
    }
    if (problem.facts.size() > kHardMaxDefeasibleFacts ||
        problem.rules.size() > kHardMaxDefeasibleRules) {
        why = "problem exceeds hard bounds";
        return false;
    }
    std::set<std::string> ids;
    for (const auto & f : problem.facts) {
        if (f.id.empty() || f.literal.atom.empty()) {
            why = "invalid fact";
            return false;
        }
        if (!ids.insert(f.id).second) {
            why = "duplicate fact/rule id";
            return false;
        }
    }
    for (const auto & r : problem.rules) {
        if (r.id.empty() || r.conclusion.atom.empty()) {
            why = "invalid rule";
            return false;
        }
        if (!ids.insert(r.id).second) {
            why = "duplicate fact/rule id";
            return false;
        }
        if (r.premises.size() > kHardMaxDefeasibleRuleLits ||
            r.exceptions.size() > kHardMaxDefeasibleRuleLits) {
            why = "rule literal list exceeds hard bounds";
            return false;
        }
        std::set<Literal, LitLess> prem;
        for (const auto & p : r.premises) {
            if (p.atom.empty()) {
                why = "empty rule premise atom";
                return false;
            }
            if (!prem.insert(p).second) {
                why = "duplicate rule premise";
                return false;
            }
        }
        std::set<Literal, LitLess> exc;
        for (const auto & e : r.exceptions) {
            if (e.atom.empty()) {
                why = "empty rule exception atom";
                return false;
            }
            if (!exc.insert(e).second) {
                why = "duplicate rule exception";
                return false;
            }
        }
    }
    return true;
}

std::string defeasible_input_canonical(const DefeasibleProblem & p,
                                       const DefeasibleConfig & c) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    jf(out, first, "max_rounds", j_uint32(c.max_rounds));
    jf(out, first, "matched_control", j_bool(c.matched_control));
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & x : p.facts) {
            if (!f) arr.push_back(',');
            f = false;
            std::string y = "{"; bool yf = true;
            jf(y, yf, "id", j_escape(x.id));
            jf(y, yf, "literal", j_literal(x.literal));
            jf(y, yf, "priority", j_int32(x.priority));
            jf(y, yf, "provenance", j_provenance(x.provenance));
            y.push_back('}');
            arr += y;
        }
        arr.push_back(']');
        jf(out, first, "facts", arr);
    }
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & x : p.rules) {
            if (!f) arr.push_back(',');
            f = false;
            std::string y = "{"; bool yf = true;
            jf(y, yf, "id", j_escape(x.id));
            std::string ps = "["; bool pf = true;
            for (const auto & l : x.premises) {
                if (!pf) ps.push_back(',');
                pf = false;
                ps += j_literal(l);
            }
            ps.push_back(']');
            jf(y, yf, "premises", ps);
            std::string es = "["; bool ef = true;
            for (const auto & l : x.exceptions) {
                if (!ef) es.push_back(',');
                ef = false;
                es += j_literal(l);
            }
            es.push_back(']');
            jf(y, yf, "exceptions", es);
            jf(y, yf, "conclusion", j_literal(x.conclusion));
            jf(y, yf, "priority", j_int32(x.priority));
            jf(y, yf, "provenance", j_provenance(x.provenance));
            y.push_back('}');
            arr += y;
        }
        arr.push_back(']');
        jf(out, first, "rules", arr);
    }
    out.push_back('}');
    return out;
}

std::map<std::string, AtomSupport> defeasible_supports(
    const DefeasibleProblem & problem,
    const std::set<Literal, LitLess> & accepted) {
    std::map<std::string, AtomSupport> sup;
    for (const auto & f : problem.facts) {
        add_support(sup[f.literal.atom], f.literal.negated, f.priority, f.id);
    }
    for (const auto & r : problem.rules) {
        bool prems = true;
        for (const auto & p : r.premises) {
            if (accepted.find(p) == accepted.end()) {
                prems = false;
                break;
            }
        }
        if (!prems) continue;
        bool excluded = false;
        for (const auto & e : r.exceptions) {
            if (accepted.find(e) != accepted.end()) {
                excluded = true;
                break;
            }
        }
        if (excluded) continue;
        add_support(sup[r.conclusion.atom], r.conclusion.negated,
                    r.priority, r.id);
    }
    return sup;
}

std::set<Literal, LitLess> defeasible_next_state(
    const std::map<std::string, AtomSupport> & sup) {
    std::set<Literal, LitLess> next;
    for (const auto & kv : sup) {
        const auto & as = kv.second;
        const bool has_pos = !as.pos.empty();
        const bool has_neg = !as.neg.empty();
        if (has_pos && has_neg) {
            const int32_t p = max_priority(as.pos);
            const int32_t n = max_priority(as.neg);
            if (p > n) next.insert({kv.first, false});
            else if (n > p) next.insert({kv.first, true});
        } else if (has_pos) {
            next.insert({kv.first, false});
        } else if (has_neg) {
            next.insert({kv.first, true});
        }
    }
    return next;
}

} // namespace

DefeasibleResult evaluate_defeasible(const DefeasibleProblem & problem,
                                     const DefeasibleConfig & config) {
    DefeasibleResult result;
    result.input_sha256 = sha256_hex(defeasible_input_canonical(problem, config));
    result.certificate.mode = "defeasible";
    result.certificate.scope = "bounded-priority-exception-fixed-point";
    result.certificate.finite_domain_only = true;
    result.certificate.unbounded_claim = false;
    result.control.enabled = config.matched_control;
    result.control.baseline_name = "ignore-exceptions-and-priorities-closure";

    std::string why;
    if (!defeasible_validate(problem, config, why)) {
        result.status = Status::InvalidArgument;
        result.certificate.claim = std::string("invalid input: ") + why;
        result.certificate.witnesses.push_back(
            {"validation", "invalid-argument", why, ""});
        result.control.baseline_ran = false;
        result.control.detail = "invalid input; baseline not run";
        seal_receipt(result.receipt, canonical_defeasible_result(result));
        return result;
    }
    if (!config.expected_input_sha256.empty() &&
        config.expected_input_sha256 != result.input_sha256) {
        result.status = Status::Tampered;
        result.certificate.claim = "input digest mismatch; tamper guard refused";
        result.certificate.witnesses.push_back(
            {"tamper", "input_sha256", result.input_sha256,
             "expected=" + config.expected_input_sha256});
        result.control.baseline_ran = false;
        result.control.detail = "tampered input; baseline not run";
        seal_receipt(result.receipt, canonical_defeasible_result(result));
        return result;
    }

    std::map<std::string, Provenance> prov_by_id;
    for (const auto & f : problem.facts) prov_by_id[f.id] = f.provenance;
    for (const auto & r : problem.rules) prov_by_id[r.id] = r.provenance;

    std::set<Literal, LitLess> current;
    for (const auto & f : problem.facts) current.insert(f.literal);
    std::set<std::string> seen;
    seen.insert(state_key(current));
    bool converged = false;
    bool oscillation = false;
    std::string oscillation_state;
    while (result.rounds < config.max_rounds) {
        const auto sup = defeasible_supports(problem, current);
        auto next = defeasible_next_state(sup);
        ++result.rounds;
        bool same = next.size() == current.size();
        if (same) {
            for (const auto & l : next) {
                if (current.find(l) == current.end()) {
                    same = false;
                    break;
                }
            }
        }
        if (same) {
            converged = true;
            break;
        }
        const std::string nk = state_key(next);
        if (seen.find(nk) != seen.end()) {
            oscillation = true;
            oscillation_state = nk;
            current = next;
            break;
        }
        seen.insert(nk);
        current = next;
    }
    result.converged = converged;

    const auto final_sup = defeasible_supports(problem, current);
    std::vector<Witness> overrides;
    std::vector<Witness> conflicts;
    for (const auto & kv : final_sup) {
        const auto & as = kv.second;
        const bool has_pos = !as.pos.empty();
        const bool has_neg = !as.neg.empty();
        if (has_pos && has_neg) {
            const int32_t p = max_priority(as.pos);
            const int32_t n = max_priority(as.neg);
            if (p == n) {
                Witness w;
                w.kind = "unresolved-conflict";
                w.key = kv.first;
                w.value = "positive_priority=" + j_int32(p) +
                          ";negative_priority=" + j_int32(n);
                w.note = conflict_ids_note(as.pos, as.neg);
                conflicts.push_back(w);
            } else {
                Witness w;
                w.kind = "preference-override";
                w.key = kv.first;
                const bool pos_wins = p > n;
                w.value = std::string("winner=") +
                          (pos_wins ? kv.first : "!" + kv.first) +
                          ";winner_priority=" + j_int32(pos_wins ? p : n) +
                          ";loser=" +
                          (pos_wins ? "!" + kv.first : kv.first) +
                          ";loser_priority=" + j_int32(pos_wins ? n : p);
                w.note = conflict_ids_note(as.pos, as.neg);
                overrides.push_back(w);
            }
        }
    }

    for (const auto & l : current) {
        auto it = final_sup.find(l.atom);
        if (it == final_sup.end()) continue;
        const auto & as = it->second;
        const auto & vec = l.negated ? as.neg : as.pos;
        if (vec.empty()) continue;
        const int32_t p = max_priority(vec);
        const auto ids = ids_at_priority(vec, p);
        result.accepted.push_back(
            make_conclusion(l, p, ids, prov_by_id));
    }
    std::sort(result.accepted.begin(), result.accepted.end(),
              [](const DefeasibleConclusion & a, const DefeasibleConclusion & b) {
                  return literal_key(a.literal) < literal_key(b.literal);
              });

    for (const auto & r : problem.rules) {
        bool prems = true;
        for (const auto & p : r.premises) {
            if (current.find(p) == current.end()) {
                prems = false;
                break;
            }
        }
        if (!prems) continue;
        bool excluded = false;
        for (const auto & e : r.exceptions) {
            if (current.find(e) != current.end()) {
                excluded = true;
                break;
            }
        }
        if (excluded) result.suppressed_rules.push_back(r.id);
    }
    std::sort(result.suppressed_rules.begin(), result.suppressed_rules.end());

    for (const auto & c : result.accepted) {
        std::string step = "accepted:" + literal_key(c.literal) +
                           ";priority=" + j_int32(c.priority) +
                           ";supports=" + join_commas(c.support_ids);
        result.certificate.steps.push_back(step);
    }

    bool status_conflict = false;
    if (oscillation) {
        result.status = Status::Conflict;
        status_conflict = true;
        result.certificate.witnesses.push_back(
            {"oscillation", "state-cycle", oscillation_state,
             "rounds=" + j_uint32(result.rounds)});
    } else if (!conflicts.empty()) {
        result.status = Status::Conflict;
        status_conflict = true;
        for (const auto & w : conflicts)
            result.certificate.witnesses.push_back(w);
    } else if (!converged) {
        result.status = Status::BudgetExhausted;
        result.certificate.witnesses.push_back(
            {"max-rounds-exhausted", "max_rounds", j_uint32(config.max_rounds),
             "no fixed point within bound"});
    } else {
        result.status = Status::Ok;
    }

    for (const auto & w : overrides)
        result.certificate.witnesses.push_back(w);
    for (const auto & id : result.suppressed_rules) {
        Witness w;
        w.kind = "rule-suppressed";
        w.key = id;
        w.value = "exception-active";
        auto it = prov_by_id.find(id);
        if (it != prov_by_id.end()) w.note = prov_tag(it->second);
        result.certificate.witnesses.push_back(w);
    }

    if (result.status == Status::Ok) {
        result.certificate.claim =
            "fixed point reached: " +
            j_uint32(static_cast<uint32_t>(result.accepted.size())) +
            " conclusion(s), " +
            j_uint32(static_cast<uint32_t>(overrides.size())) +
            " override(s), " +
            j_uint32(static_cast<uint32_t>(result.suppressed_rules.size())) +
            " suppressed rule(s)";
    } else if (result.status == Status::Conflict) {
        result.certificate.claim =
            "unresolved defeasible conflict (oscillation=" +
            std::string(oscillation ? "1" : "0") +
            "; conflicting_atoms=" +
            j_uint32(static_cast<uint32_t>(conflicts.size())) + ")";
    } else if (result.status == Status::BudgetExhausted) {
        result.certificate.claim = "defeasible fixed point not reached within max_rounds";
    } else {
        result.certificate.claim = "evaluation failed";
    }

    if (config.matched_control) {
        // Naive closure: ignores exceptions, priorities and conflicts.
        std::set<Literal, LitLess> naive;
        for (const auto & f : problem.facts) naive.insert(f.literal);
        bool naive_changed = true;
        uint32_t naive_rounds = 0;
        while (naive_changed && naive_rounds < config.max_rounds) {
            naive_changed = false;
            ++naive_rounds;
            for (const auto & r : problem.rules) {
                bool prems = true;
                for (const auto & p : r.premises) {
                    if (naive.find(p) == naive.end()) {
                        prems = false;
                        break;
                    }
                }
                if (!prems) continue;
                if (naive.insert(r.conclusion).second) naive_changed = true;
            }
        }
        bool naive_conflict = false;
        std::set<std::string> naive_atoms_both;
        std::map<std::string, bool> polarity;
        for (const auto & l : naive) {
            auto it = polarity.find(l.atom);
            if (it == polarity.end()) {
                polarity[l.atom] = l.negated;
            } else if (it->second != l.negated) {
                naive_atoms_both.insert(l.atom);
            }
        }
        if (!naive_atoms_both.empty()) naive_conflict = true;
        std::vector<std::string> naive_keys;
        for (const auto & l : naive) {
            if (naive_atoms_both.find(l.atom) != naive_atoms_both.end()) continue;
            naive_keys.push_back(literal_key(l));
        }
        std::sort(naive_keys.begin(), naive_keys.end());
        std::vector<std::string> engine_keys;
        for (const auto & c : result.accepted)
            engine_keys.push_back(literal_key(c.literal));
        std::sort(engine_keys.begin(), engine_keys.end());
        result.control.baseline_ran = true;
        result.control.baseline_would_accept = !naive_conflict;
        result.control.baseline_agrees =
            (status_conflict == naive_conflict) && (engine_keys == naive_keys) &&
            (result.status == Status::Ok ||
             result.status == Status::Conflict);
        result.control.detail =
            std::string("naive_conflict=") + (naive_conflict ? "1" : "0") +
            ";naive_accepted=" +
            j_uint32(static_cast<uint32_t>(naive_keys.size())) +
            ";engine_accepted=" +
            j_uint32(static_cast<uint32_t>(engine_keys.size())) +
            ";naive_conflict_atoms=" +
            j_uint32(static_cast<uint32_t>(naive_atoms_both.size()));
    } else {
        result.control.baseline_ran = false;
        result.control.detail = "matched control disabled";
    }

    seal_receipt(result.receipt, canonical_defeasible_result(result));
    return result;
}

std::string canonical_defeasible_result(const DefeasibleResult & result) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "mode", j_escape("defeasible"));
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    jf(out, first, "status", j_int32(static_cast<int32_t>(result.status)));
    jf(out, first, "status_reason", j_escape(status_reason(result.status)));
    jf(out, first, "input_sha256", j_escape(result.input_sha256));
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & c : result.accepted) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "literal", j_literal(c.literal));
            jf(x, ff, "priority", j_int32(c.priority));
            jf(x, ff, "support_ids", j_str_array(c.support_ids));
            std::string pv = "[";
            bool pf = true;
            for (const auto & p : c.support_provenance) {
                if (!pf) pv.push_back(',');
                pf = false;
                pv += j_provenance(p);
            }
            pv.push_back(']');
            jf(x, ff, "support_provenance", pv);
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "accepted", arr);
    }
    jf(out, first, "suppressed_rules", j_str_array(result.suppressed_rules));
    jf(out, first, "certificate", j_certificate(result.certificate));
    jf(out, first, "control", j_control(result.control));
    jf(out, first, "rounds", j_uint32(result.rounds));
    jf(out, first, "converged", j_bool(result.converged));
    jf(out, first, "notes", j_str_array(result.notes));
    out.push_back('}');
    return out;
}

bool verify_defeasible_result(const DefeasibleResult & result) {
    const std::string canonical = canonical_defeasible_result(result);
    return result.receipt.canonical_json == canonical &&
           result.receipt.sha256 == sha256_hex(canonical) &&
           verify_receipt(result.receipt);
}

// =============================================================================
// 5. Temporal validity windows + event precedence
// =============================================================================

namespace {

bool temporal_validate(const TemporalProblem & problem,
                       const TemporalConfig & config, std::string & why) {
    if (config.query_ticks.empty() ||
        config.query_ticks.size() > kHardMaxTemporalTicks) {
        why = "query_ticks must be non-empty and within bounds";
        return false;
    }
    if (problem.claims.size() > kHardMaxTemporalClaims ||
        problem.events.size() > kHardMaxTemporalEvents) {
        why = "problem exceeds hard bounds";
        return false;
    }
    std::set<std::string> ids;
    for (const auto & c : problem.claims) {
        if (c.id.empty() || c.literal.atom.empty()) {
            why = "invalid temporal claim";
            return false;
        }
        if (c.valid_from >= c.valid_to) {
            why = "claim validity window must satisfy valid_from < valid_to";
            return false;
        }
        if (!ids.insert(c.id).second) {
            why = "duplicate claim/event id";
            return false;
        }
    }
    for (const auto & e : problem.events) {
        if (e.id.empty() || e.literal.atom.empty()) {
            why = "invalid temporal event";
            return false;
        }
        if (!ids.insert(e.id).second) {
            why = "duplicate claim/event id";
            return false;
        }
    }
    return true;
}

std::string temporal_input_canonical(const TemporalProblem & p,
                                     const TemporalConfig & c) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    std::vector<int64_t> ticks = c.query_ticks;
    std::sort(ticks.begin(), ticks.end());
    ticks.erase(std::unique(ticks.begin(), ticks.end()), ticks.end());
    std::string ta = "[";
    bool tf = true;
    for (int64_t t : ticks) {
        if (!tf) ta.push_back(',');
        tf = false;
        ta += j_int64(t);
    }
    ta.push_back(']');
    jf(out, first, "query_ticks", ta);
    jf(out, first, "matched_control", j_bool(c.matched_control));
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & x : p.claims) {
            if (!f) arr.push_back(',');
            f = false;
            std::string y = "{"; bool yf = true;
            jf(y, yf, "id", j_escape(x.id));
            jf(y, yf, "literal", j_literal(x.literal));
            jf(y, yf, "valid_from", j_int64(x.valid_from));
            jf(y, yf, "valid_to", j_int64(x.valid_to));
            jf(y, yf, "priority", j_int32(x.priority));
            jf(y, yf, "provenance", j_provenance(x.provenance));
            y.push_back('}');
            arr += y;
        }
        arr.push_back(']');
        jf(out, first, "claims", arr);
    }
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & x : p.events) {
            if (!f) arr.push_back(',');
            f = false;
            std::string y = "{"; bool yf = true;
            jf(y, yf, "id", j_escape(x.id));
            jf(y, yf, "literal", j_literal(x.literal));
            jf(y, yf, "timestamp", j_int64(x.timestamp));
            jf(y, yf, "priority", j_int32(x.priority));
            jf(y, yf, "provenance", j_provenance(x.provenance));
            y.push_back('}');
            arr += y;
        }
        arr.push_back(']');
        jf(out, first, "events", arr);
    }
    out.push_back('}');
    return out;
}

} // namespace

TemporalResult evaluate_temporal(const TemporalProblem & problem,
                                 const TemporalConfig & config) {
    TemporalResult result;
    result.input_sha256 = sha256_hex(temporal_input_canonical(problem, config));
    result.certificate.mode = "temporal";
    result.certificate.scope = "half-open-validity-windows-and-event-precedence";
    result.certificate.finite_domain_only = true;
    result.certificate.unbounded_claim = false;
    result.control.enabled = config.matched_control;
    result.control.baseline_name =
        "ignore-priorities-and-event-precedence-all-active";

    std::string why;
    if (!temporal_validate(problem, config, why)) {
        result.status = Status::InvalidArgument;
        result.certificate.claim = std::string("invalid input: ") + why;
        result.certificate.witnesses.push_back(
            {"validation", "invalid-argument", why, ""});
        result.control.baseline_ran = false;
        result.control.detail = "invalid input; baseline not run";
        seal_receipt(result.receipt, canonical_temporal_result(result));
        return result;
    }
    if (!config.expected_input_sha256.empty() &&
        config.expected_input_sha256 != result.input_sha256) {
        result.status = Status::Tampered;
        result.certificate.claim = "input digest mismatch; tamper guard refused";
        result.certificate.witnesses.push_back(
            {"tamper", "input_sha256", result.input_sha256,
             "expected=" + config.expected_input_sha256});
        result.control.baseline_ran = false;
        result.control.detail = "tampered input; baseline not run";
        seal_receipt(result.receipt, canonical_temporal_result(result));
        return result;
    }

    std::map<std::string, Provenance> prov_by_id;
    for (const auto & c : problem.claims) prov_by_id[c.id] = c.provenance;
    for (const auto & e : problem.events) prov_by_id[e.id] = e.provenance;

    std::vector<int64_t> ticks = config.query_ticks;
    std::sort(ticks.begin(), ticks.end());
    ticks.erase(std::unique(ticks.begin(), ticks.end()), ticks.end());

    bool any_conflict = false;
    for (int64_t tick : ticks) {
        TemporalSnapshot snap;
        snap.tick = tick;
        std::map<std::string, AtomSupport> sup;

        for (const auto & c : problem.claims) {
            if (c.valid_from <= tick && tick < c.valid_to) {
                add_support(sup[c.literal.atom], c.literal.negated,
                            c.priority, c.id);
            }
        }

        std::map<std::string, std::vector<const TemporalEvent *>> ev_by_atom;
        for (const auto & e : problem.events) {
            if (e.timestamp <= tick)
                ev_by_atom[e.literal.atom].push_back(&e);
        }
        std::vector<Witness> event_precedence;
        for (const auto & kv : ev_by_atom) {
            const auto & evs = kv.second;
            if (evs.empty()) continue;
            if (evs.size() == 1u) {
                add_support(sup[kv.first], evs[0]->literal.negated,
                            evs[0]->priority, evs[0]->id);
                continue;
            }
            int64_t latest_ts = evs[0]->timestamp;
            for (const auto * e : evs)
                if (e->timestamp > latest_ts) latest_ts = e->timestamp;
            int32_t best_prio = INT32_MIN;
            for (const auto * e : evs) {
                if (e->timestamp == latest_ts && e->priority > best_prio)
                    best_prio = e->priority;
            }
            size_t kept = 0;
            for (const auto * e : evs) {
                if (e->timestamp == latest_ts && e->priority == best_prio) {
                    add_support(sup[kv.first], e->literal.negated,
                                e->priority, e->id);
                    ++kept;
                }
            }
            if (kept < evs.size()) {
                Witness w;
                w.kind = "event-precedence";
                w.key = kv.first;
                w.value = "latest_ts=" + j_int64(latest_ts) +
                          ";winner_priority=" + j_int32(best_prio) +
                          ";considered=" +
                          j_uint32(static_cast<uint32_t>(evs.size())) +
                          ";kept=" +
                          j_uint32(static_cast<uint32_t>(kept));
                w.note = "tick=" + j_int64(tick);
                int64_t latest_ts2 = latest_ts;
                std::vector<std::string> ignored_ids;
                for (const auto * e : evs) {
                    if (!(e->timestamp == latest_ts2 && e->priority == best_prio))
                        ignored_ids.push_back(e->id);
                }
                std::sort(ignored_ids.begin(), ignored_ids.end());
                w.note += ";ignored=[" + join_commas(ignored_ids) + "]";
                event_precedence.push_back(w);
            }
        }

        std::vector<Witness> overrides = event_precedence;
        std::vector<Witness> conflicts;
        for (const auto & kv : sup) {
            const auto & as = kv.second;
            const bool has_pos = !as.pos.empty();
            const bool has_neg = !as.neg.empty();
            if (!has_pos && !has_neg) continue;
            const int32_t p = has_pos ? max_priority(as.pos) : INT32_MIN;
            const int32_t n = has_neg ? max_priority(as.neg) : INT32_MIN;
            if (has_pos && has_neg && p == n) {
                Witness w;
                w.kind = "unresolved-conflict";
                w.key = kv.first;
                w.value = "positive_priority=" + j_int32(p) +
                          ";negative_priority=" + j_int32(n);
                w.note = conflict_ids_note(as.pos, as.neg) +
                         ";tick=" + j_int64(tick);
                conflicts.push_back(w);
                continue;
            }
            bool choose_neg = false;
            if (has_pos && has_neg) {
                choose_neg = n > p;
                Witness w;
                w.kind = "priority-override";
                w.key = kv.first;
                w.value = std::string("winner=") +
                          (choose_neg ? "!" + kv.first : kv.first) +
                          ";winner_priority=" + j_int32(choose_neg ? n : p) +
                          ";loser=" +
                          (choose_neg ? kv.first : "!" + kv.first) +
                          ";loser_priority=" + j_int32(choose_neg ? p : n);
                w.note = conflict_ids_note(as.pos, as.neg) +
                         ";tick=" + j_int64(tick);
                overrides.push_back(w);
            } else {
                choose_neg = has_neg;
            }
            const auto & vec = choose_neg ? as.neg : as.pos;
            const int32_t prio = choose_neg ? n : p;
            const auto ids = ids_at_priority(vec, prio);
            snap.accepted.push_back(make_conclusion(
                {kv.first, choose_neg}, prio, ids, prov_by_id));
        }
        std::sort(snap.accepted.begin(), snap.accepted.end(),
                  [](const DefeasibleConclusion & a, const DefeasibleConclusion & b) {
                      return literal_key(a.literal) < literal_key(b.literal);
                  });
        std::sort(conflicts.begin(), conflicts.end(),
                  [](const Witness & a, const Witness & b) {
                      if (a.kind != b.kind) return a.kind < b.kind;
                      if (a.key != b.key) return a.key < b.key;
                      return a.value < b.value;
                  });
        std::sort(overrides.begin(), overrides.end(),
                  [](const Witness & a, const Witness & b) {
                      if (a.kind != b.kind) return a.kind < b.kind;
                      if (a.key != b.key) return a.key < b.key;
                      return a.value < b.value;
                  });
        snap.conflicts = conflicts;
        snap.overrides = overrides;
        snap.status = conflicts.empty() ? Status::Ok : Status::Conflict;
        if (snap.status == Status::Conflict) any_conflict = true;
        result.snapshots.push_back(snap);
    }

    result.status = any_conflict ? Status::Conflict : Status::Ok;
    for (const auto & snap : result.snapshots) {
        std::vector<std::string> keys;
        for (const auto & c : snap.accepted)
            keys.push_back(literal_key(c.literal));
        result.certificate.steps.push_back(
            "tick:" + j_int64(snap.tick) + ";status=" +
            std::string(status_reason(snap.status)) + ";accepted=[" +
            join_commas(keys) + "]");
        for (const auto & c : snap.accepted) {
            std::string step = "tick:" + j_int64(snap.tick) +
                               ";accepted:" + literal_key(c.literal) +
                               ";priority=" + j_int32(c.priority) +
                               ";supports=" + join_commas(c.support_ids);
            result.certificate.steps.push_back(step);
        }
        for (const auto & w : snap.conflicts)
            result.certificate.witnesses.push_back(w);
        for (const auto & w : snap.overrides)
            result.certificate.witnesses.push_back(w);
    }
    result.certificate.claim =
        std::string(any_conflict ? "unresolved temporal conflict on " : "evaluated ") +
        j_uint32(static_cast<uint32_t>(result.snapshots.size())) +
        std::string(" tick(s); conflict_ticks=") +
        [&]() {
            uint32_t n = 0;
            for (const auto & s : result.snapshots)
                if (s.status == Status::Conflict) ++n;
            return j_uint32(n);
        }();

    if (config.matched_control) {
        bool all_agree = true;
        uint32_t mismatches = 0;
        bool any_naive_conflict = false;
        for (const auto & snap : result.snapshots) {
            const int64_t tick = snap.tick;
            std::map<std::string, std::pair<std::set<std::string>,
                                            std::set<std::string>>> active;
            for (const auto & c : problem.claims) {
                if (c.valid_from <= tick && tick < c.valid_to) {
                    auto & a = active[c.literal.atom];
                    (c.literal.negated ? a.second : a.first).insert(c.id);
                }
            }
            for (const auto & e : problem.events) {
                if (e.timestamp <= tick) {
                    auto & a = active[e.literal.atom];
                    (e.literal.negated ? a.second : a.first).insert(e.id);
                }
            }
            bool naive_conflict = false;
            std::vector<std::string> naive_keys;
            for (const auto & kv : active) {
                const bool has_pos = !kv.second.first.empty();
                const bool has_neg = !kv.second.second.empty();
                if (has_pos && has_neg) {
                    naive_conflict = true;
                } else if (has_pos) {
                    naive_keys.push_back(kv.first);
                } else if (has_neg) {
                    naive_keys.push_back("!" + kv.first);
                }
            }
            std::sort(naive_keys.begin(), naive_keys.end());
            if (naive_conflict) any_naive_conflict = true;
            std::vector<std::string> engine_keys;
            for (const auto & c : snap.accepted)
                engine_keys.push_back(literal_key(c.literal));
            std::sort(engine_keys.begin(), engine_keys.end());
            const bool engine_conflict = snap.status == Status::Conflict;
            if (engine_conflict != naive_conflict || engine_keys != naive_keys) {
                all_agree = false;
                ++mismatches;
            }
        }
        result.control.baseline_ran = true;
        result.control.baseline_would_accept = !any_naive_conflict;
        result.control.baseline_agrees = all_agree;
        result.control.detail =
            std::string("ticks=") +
            j_uint32(static_cast<uint32_t>(result.snapshots.size())) +
            ";mismatched_ticks=" + j_uint32(mismatches) +
            ";naive_conflict=" + (any_naive_conflict ? "1" : "0");
    } else {
        result.control.baseline_ran = false;
        result.control.detail = "matched control disabled";
    }

    seal_receipt(result.receipt, canonical_temporal_result(result));
    return result;
}

std::string canonical_temporal_result(const TemporalResult & result) {
    std::string out = "{";
    bool first = true;
    jf(out, first, "mode", j_escape("temporal"));
    jf(out, first, "version", j_uint32(kReasonModesVersion));
    jf(out, first, "status", j_int32(static_cast<int32_t>(result.status)));
    jf(out, first, "status_reason", j_escape(status_reason(result.status)));
    jf(out, first, "input_sha256", j_escape(result.input_sha256));
    {
        std::string arr = "[";
        bool f = true;
        for (const auto & snap : result.snapshots) {
            if (!f) arr.push_back(',');
            f = false;
            std::string x = "{"; bool ff = true;
            jf(x, ff, "tick", j_int64(snap.tick));
            jf(x, ff, "status", j_int32(static_cast<int32_t>(snap.status)));
            jf(x, ff, "status_reason", j_escape(status_reason(snap.status)));
            std::string acc = "["; bool af = true;
            for (const auto & c : snap.accepted) {
                if (!af) acc.push_back(',');
                af = false;
                std::string y = "{"; bool yf = true;
                jf(y, yf, "literal", j_literal(c.literal));
                jf(y, yf, "priority", j_int32(c.priority));
                jf(y, yf, "support_ids", j_str_array(c.support_ids));
                std::string pv = "[";
                bool pf = true;
                for (const auto & p : c.support_provenance) {
                    if (!pf) pv.push_back(',');
                    pf = false;
                    pv += j_provenance(p);
                }
                pv.push_back(']');
                jf(y, yf, "support_provenance", pv);
                y.push_back('}');
                acc += y;
            }
            acc.push_back(']');
            jf(x, ff, "accepted", acc);
            jf(x, ff, "conflicts", j_witness_array(snap.conflicts));
            jf(x, ff, "overrides", j_witness_array(snap.overrides));
            x.push_back('}');
            arr += x;
        }
        arr.push_back(']');
        jf(out, first, "snapshots", arr);
    }
    jf(out, first, "certificate", j_certificate(result.certificate));
    jf(out, first, "control", j_control(result.control));
    jf(out, first, "notes", j_str_array(result.notes));
    out.push_back('}');
    return out;
}

bool verify_temporal_result(const TemporalResult & result) {
    const std::string canonical = canonical_temporal_result(result);
    return result.receipt.canonical_json == canonical &&
           result.receipt.sha256 == sha256_hex(canonical) &&
           verify_receipt(result.receipt);
}

} // namespace reason_modes
} // namespace cyber_llama
