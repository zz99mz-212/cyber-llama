// Deterministic answer/evidence attribution and faithfulness evaluator
// (cyber-llama, clean-room prototype, R208). Classical scalar CPU only.
// See attribution.hpp for the scope statement and typed-status contract.

#include "cyber_llama/attribution.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace attribution {

namespace {

bool finite(double value) noexcept { return std::isfinite(value); }

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

uint32_t rotate_right(uint32_t value, uint32_t amount) {
    return (value >> amount) | (value << (32u - amount));
}

const uint32_t kSha256Round[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

}  // namespace

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "classical deterministic CPU attribution/faithfulness prototype; "
           "synthetic fixtures only; lexical relation heuristic, not an NLI "
           "model; no quantum algorithm or speedup; not a production call path";
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::NoData: return "NoData";
        case Status::Rejected: return "Rejected";
    }
    return "NoData";
}

std::string status_token(Status status, const std::string & reason) {
    switch (status) {
        case Status::Ok: return "OBSERVED";
        case Status::NoData:
            return reason.empty() ? "NODATA:unspecified" : "NODATA:" + reason;
        case Status::Rejected:
            return reason.empty() ? "RED:unspecified" : "RED:" + reason;
    }
    return "NODATA:unspecified";
}

std::string sha256_hex(std::string_view text) {
    std::array<uint32_t, 8> state = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                    0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                    0x1f83d9abu, 0x5be0cd19u};
    std::vector<uint8_t> message(text.begin(), text.end());
    const uint64_t bit_length = static_cast<uint64_t>(message.size()) * 8u;
    message.push_back(0x80u);
    while (message.size() % 64u != 56u) {
        message.push_back(0u);
    }
    for (int shift = 7; shift >= 0; --shift) {
        message.push_back(
            static_cast<uint8_t>((bit_length >> (shift * 8)) & 0xffu));
    }

    for (std::size_t offset = 0; offset < message.size(); offset += 64u) {
        uint32_t w[64];
        for (std::size_t i = 0; i < 16; ++i) {
            const std::size_t at = offset + 4u * i;
            w[i] = (static_cast<uint32_t>(message[at]) << 24) |
                   (static_cast<uint32_t>(message[at + 1]) << 16) |
                   (static_cast<uint32_t>(message[at + 2]) << 8) |
                   static_cast<uint32_t>(message[at + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotate_right(w[i - 15], 7) ^
                                rotate_right(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotate_right(w[i - 2], 17) ^
                                rotate_right(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^
                                rotate_right(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = h + s1 + ch + kSha256Round[i] + w[i];
            const uint32_t s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^
                                rotate_right(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint32_t word : state) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHex[(word >> shift) & 0xfu]);
        }
    }
    return out;
}

bool is_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != 64u) return false;
    for (char c : hex) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

const char * evidence_kind_name(EvidenceKind kind) noexcept {
    switch (kind) {
        case EvidenceKind::Retrieved: return "retrieved";
        case EvidenceKind::Parametric: return "parametric";
        case EvidenceKind::Tool: return "tool";
        case EvidenceKind::Memory: return "memory";
    }
    return "retrieved";
}

const char * relation_name(Relation relation) noexcept {
    switch (relation) {
        case Relation::Support: return "support";
        case Relation::Contradict: return "contradict";
        case Relation::Neutral: return "neutral";
    }
    return "neutral";
}

const char * claim_class_name(ClaimClass cls) noexcept {
    switch (cls) {
        case ClaimClass::Supported: return "supported";
        case ClaimClass::Contradicted: return "contradicted";
        case ClaimClass::Unattributed: return "unattributed";
    }
    return "unattributed";
}

namespace {

// ---------------------------------------------------------------------------
// Deterministic text analysis
// ---------------------------------------------------------------------------

std::string lower_ascii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        const unsigned char u = static_cast<unsigned char>(c);
        out.push_back((u >= 'A' && u <= 'Z') ? static_cast<char>(u + 32u) : c);
    }
    return out;
}

void replace_all(std::string & text, std::string_view from,
                 std::string_view to) {
    if (from.empty()) return;
    std::size_t at = 0;
    while ((at = text.find(from, at)) != std::string::npos) {
        text.replace(at, from.size(), to);
        at += to.size();
    }
}

std::string expand_contractions(std::string_view lower) {
    std::string text(lower);
    replace_all(text, "won't", "will not");
    replace_all(text, "can't", "can not");
    replace_all(text, "shan't", "shall not");
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        if (i + 2u < text.size() && text[i] == 'n' && text[i + 1] == '\'' &&
            text[i + 2] == 't') {
            out += " not ";
            i += 3u;
        } else {
            out.push_back(text[i]);
            ++i;
        }
    }
    return out;
}

std::vector<std::string> raw_tokens(std::string_view text) {
    const std::string expanded = expand_contractions(lower_ascii(text));
    std::vector<std::string> out;
    std::string current;
    for (char c : expanded) {
        const bool alnum = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
        if (alnum) {
            current.push_back(c);
        } else if (!current.empty()) {
            out.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) out.push_back(current);
    return out;
}

bool is_negation(const std::string & token) {
    static const std::set<std::string> kSet = {
        "not", "no", "never", "neither", "nor", "none", "cannot", "without",
        "denies", "denied", "false", "refutes", "refuted", "contradicts",
        "incorrect", "untrue", "lacks", "lacking", "absent"};
    return kSet.count(token) != 0;
}

bool is_stopword(const std::string & token) {
    static const std::set<std::string> kSet = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "am", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as",
        "and", "or", "but", "if", "then", "than", "that", "this", "these",
        "those", "it", "its", "he", "she", "they", "them", "his", "her",
        "their", "we", "you", "i", "me", "my", "our", "your", "has", "have",
        "had", "do", "does", "did", "will", "would", "shall", "should", "can",
        "could", "may", "might", "must", "into", "over", "under", "about",
        "across", "after", "before", "between", "during", "through", "up",
        "down", "out", "off", "again", "further", "once", "here", "there",
        "when", "where", "why", "how", "all", "any", "both", "each", "few",
        "more", "most", "other", "some", "such", "own", "same", "so", "too",
        "very", "just", "also", "s", "t", "d", "ll", "re", "ve", "m", "o"};
    return kSet.count(token) != 0;
}

struct TextTokens {
    std::vector<std::string> content;  // sorted unique, stop words removed
    bool negated = false;             // parity of negation cues
};

TextTokens analyze_text(std::string_view text) {
    TextTokens out;
    std::set<std::string> unique;
    for (const std::string & token : raw_tokens(text)) {
        if (is_negation(token)) {
            out.negated = !out.negated;
            continue;
        }
        if (is_stopword(token)) continue;
        unique.insert(token);
    }
    out.content.assign(unique.begin(), unique.end());
    return out;
}

// ---------------------------------------------------------------------------
// Pair scoring
// ---------------------------------------------------------------------------

struct ScoredPair {
    Relation relation = Relation::Neutral;
    double coverage = 0.0;
    double strength = 0.0;
    bool polarity_mismatch = false;
};

ScoredPair score_pair(const TextTokens & claim, const TextTokens & evidence,
                      double reliability, const Config & config) {
    ScoredPair out;
    std::size_t matched = 0;
    for (const std::string & token : claim.content) {
        if (std::binary_search(evidence.content.begin(), evidence.content.end(),
                               token)) {
            ++matched;
        }
    }
    out.coverage = claim.content.empty()
                       ? 0.0
                       : static_cast<double>(matched) /
                             static_cast<double>(claim.content.size());
    out.polarity_mismatch = claim.negated != evidence.negated;
    if (matched > 0) {
        if (out.polarity_mismatch && out.coverage >= config.conflict_threshold) {
            out.relation = Relation::Contradict;
        } else if (!out.polarity_mismatch &&
                   out.coverage >= config.support_threshold) {
            out.relation = Relation::Support;
        }
    }
    if (out.relation != Relation::Neutral) {
        out.strength = out.coverage * reliability;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Core attribution pass (used by the main report and by both controls)
// ---------------------------------------------------------------------------

struct CoreResult {
    Metrics metrics;
    std::vector<ClaimAttribution> claims;
    std::vector<PairAttribution> pairs;
};

CoreResult attribute_core(const std::vector<Claim> & claims,
                          const std::vector<Evidence> & evidence,
                          const std::vector<TextTokens> & evidence_tokens,
                          const Config & config) {
    CoreResult out;
    std::map<std::pair<std::string, std::string>, PairAttribution> pair_map;
    uint32_t citations = 0;
    uint32_t precise = 0;
    uint32_t cited_supported_claims = 0;
    uint32_t claims_with_support = 0;

    for (const Claim & claim : claims) {
        const TextTokens claim_tokens = analyze_text(claim.text);
        ClaimAttribution attr;
        attr.claim_id = claim.id;
        attr.cited = !claim.citations.empty();

        bool have_best_support = false;
        bool have_best_contradiction = false;
        bool cited_contradiction = false;
        PairAttribution best_support;
        PairAttribution best_contradiction;

        for (std::size_t i = 0; i < evidence.size(); ++i) {
            const Evidence & item = evidence[i];
            const ScoredPair scored =
                score_pair(claim_tokens, evidence_tokens[i], item.reliability,
                           config);
            const bool cited =
                std::binary_search(claim.citations.begin(),
                                   claim.citations.end(), item.id);

            PairAttribution pair;
            pair.claim_id = claim.id;
            pair.evidence_id = item.id;
            pair.relation = scored.relation;
            pair.coverage = scored.coverage;
            pair.strength = scored.strength;
            pair.cited = cited;
            pair.polarity_mismatch = scored.polarity_mismatch;

            if (scored.relation == Relation::Support) {
                attr.has_supporting_evidence = true;
                attr.supporting_evidence.push_back(item.id);
                attr.best_support = std::max(attr.best_support, scored.strength);
                if (cited) {
                    attr.cited_supporting_evidence.push_back(item.id);
                    attr.best_cited_support =
                        std::max(attr.best_cited_support, scored.strength);
                }
                if (!have_best_support ||
                    scored.strength > best_support.strength) {
                    best_support = pair;
                    have_best_support = true;
                }
            } else if (scored.relation == Relation::Contradict) {
                attr.has_contradicting_evidence = true;
                attr.contradicting_evidence.push_back(item.id);
                attr.best_contradiction =
                    std::max(attr.best_contradiction, scored.strength);
                if (cited) {
                    attr.best_cited_contradiction =
                        std::max(attr.best_cited_contradiction, scored.strength);
                    cited_contradiction = true;
                }
                if (!have_best_contradiction ||
                    scored.strength > best_contradiction.strength) {
                    best_contradiction = pair;
                    have_best_contradiction = true;
                }
            }

            if (cited) {
                ++citations;
                if (scored.relation == Relation::Support) ++precise;
                pair_map[std::make_pair(claim.id, item.id)] = pair;
            }
        }

        const bool cited_support = !attr.cited_supporting_evidence.empty();
        if (cited_contradiction &&
            (!cited_support ||
             attr.best_cited_contradiction >= attr.best_cited_support)) {
            attr.cls = ClaimClass::Contradicted;
        } else if (cited_support) {
            attr.cls = ClaimClass::Supported;
        } else {
            attr.cls = ClaimClass::Unattributed;
        }

        attr.missing_citation = attr.has_supporting_evidence && !cited_support;
        attr.conflict =
            attr.has_supporting_evidence && attr.has_contradicting_evidence;
        attr.margin = attr.best_support - attr.best_contradiction;

        if (have_best_support) {
            pair_map[std::make_pair(claim.id, best_support.evidence_id)] =
                best_support;
        }
        if (have_best_contradiction) {
            pair_map[std::make_pair(claim.id,
                                    best_contradiction.evidence_id)] =
                best_contradiction;
        }

        if (attr.has_supporting_evidence) ++claims_with_support;
        if (cited_support) ++cited_supported_claims;
        out.claims.push_back(attr);
    }

    Metrics & metrics = out.metrics;
    metrics.claims = static_cast<uint32_t>(out.claims.size());
    metrics.citations = citations;
    metrics.precise_citations = precise;
    double margin_sum = 0.0;
    double ambiguity_sum = 0.0;
    for (const ClaimAttribution & attr : out.claims) {
        if (attr.cls == ClaimClass::Supported) ++metrics.supported;
        if (attr.cls == ClaimClass::Contradicted) ++metrics.contradicted;
        if (attr.cls == ClaimClass::Unattributed) ++metrics.unattributed;
        if (attr.cited) ++metrics.cited_claims;
        if (attr.missing_citation) ++metrics.missing_citation_claims;
        if (attr.cls == ClaimClass::Unattributed &&
            !attr.has_supporting_evidence) {
            ++metrics.hallucinated_claims;
        }
        if (attr.conflict) ++metrics.conflicts;
        margin_sum += attr.margin;
        ambiguity_sum += 1.0 - std::min(1.0, std::fabs(attr.margin));
    }

    const double count = static_cast<double>(metrics.claims);
    if (metrics.claims > 0) {
        metrics.faithfulness_fraction =
            static_cast<double>(metrics.supported) / count;
        metrics.support_fraction =
            static_cast<double>(claims_with_support) / count;
        metrics.contradiction_fraction =
            static_cast<double>(metrics.contradicted) / count;
        metrics.unattributed_fraction =
            static_cast<double>(metrics.unattributed) / count;
        metrics.citation_coverage =
            static_cast<double>(metrics.cited_claims) / count;
        metrics.mean_margin = margin_sum / count;
        metrics.uncertainty = ambiguity_sum / count;
    }
    if (citations > 0) {
        metrics.citation_precision =
            static_cast<double>(precise) / static_cast<double>(citations);
    }
    if (claims_with_support > 0) {
        metrics.citation_recall =
            static_cast<double>(cited_supported_claims) /
            static_cast<double>(claims_with_support);
    }

    for (const auto & entry : pair_map) out.pairs.push_back(entry.second);
    return out;
}

// ---------------------------------------------------------------------------
// Influence: observed masking deltas or a leave-one-out support proxy
// ---------------------------------------------------------------------------

std::vector<Influence> compute_influence(
    const std::vector<Claim> & claims, const std::vector<Evidence> & evidence,
    const std::vector<TextTokens> & evidence_tokens,
    const std::map<std::string, double> & observed, const Config & config) {
    struct CitedSupport {
        std::string evidence_id;
        double strength = 0.0;
    };
    std::vector<std::vector<CitedSupport>> per_claim(claims.size());
    for (std::size_t c = 0; c < claims.size(); ++c) {
        const TextTokens claim_tokens = analyze_text(claims[c].text);
        for (const std::string & id : claims[c].citations) {
            const auto it = std::lower_bound(
                evidence.begin(), evidence.end(), id,
                [](const Evidence & item, const std::string & value) {
                    return item.id < value;
                });
            if (it == evidence.end() || it->id != id) continue;
            const std::size_t index =
                static_cast<std::size_t>(it - evidence.begin());
            const ScoredPair scored =
                score_pair(claim_tokens, evidence_tokens[index],
                           it->reliability, config);
            if (scored.relation == Relation::Support) {
                per_claim[c].push_back({id, scored.strength});
            }
        }
    }

    std::vector<Influence> out;
    out.reserve(evidence.size());
    for (const Evidence & item : evidence) {
        Influence influence;
        influence.evidence_id = item.id;
        const auto observed_it = observed.find(item.id);
        if (observed_it != observed.end()) {
            influence.delta = observed_it->second;
            influence.observed = true;
        } else {
            double delta = 0.0;
            for (std::size_t c = 0; c < claims.size(); ++c) {
                double best = 0.0;
                double without = 0.0;
                for (const CitedSupport & support : per_claim[c]) {
                    best = std::max(best, support.strength);
                    if (support.evidence_id != item.id) {
                        without = std::max(without, support.strength);
                    }
                }
                delta += best - without;
            }
            influence.delta = delta;
        }
        out.push_back(influence);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Matched controls
// ---------------------------------------------------------------------------

struct Lcg {
    uint64_t state;
    explicit Lcg(uint64_t seed) : state(seed != 0u ? seed : 1u) {}
    uint64_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state;
    }
};

std::vector<Claim> with_random_citations(const std::vector<Claim> & claims,
                                        uint64_t seed) {
    std::vector<std::string> slots;
    std::vector<std::size_t> counts;
    counts.reserve(claims.size());
    for (const Claim & claim : claims) {
        counts.push_back(claim.citations.size());
        slots.insert(slots.end(), claim.citations.begin(),
                     claim.citations.end());
    }
    Lcg rng(seed);
    const std::vector<std::string> original = slots;
    for (std::size_t i = slots.size(); i > 1; --i) {
        const std::size_t j = static_cast<std::size_t>(rng.next() % i);
        std::swap(slots[i - 1], slots[j]);
    }
    // A matched random control that happens to reproduce the identity
    // permutation carries no signal. Rotate deterministically in that case so
    // the control is always a non-trivial re-citation (when possible).
    if (slots.size() >= 2u && slots == original) {
        std::rotate(slots.begin(), slots.begin() + 1, slots.end());
    }
    std::vector<Claim> out = claims;
    std::size_t at = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i].citations.clear();
        for (std::size_t k = 0; k < counts[i] && at < slots.size(); ++k) {
            out[i].citations.push_back(slots[at++]);
        }
        std::sort(out[i].citations.begin(), out[i].citations.end());
        out[i].citations.erase(
            std::unique(out[i].citations.begin(), out[i].citations.end()),
            out[i].citations.end());
    }
    return out;
}

std::vector<Claim> with_no_citations(const std::vector<Claim> & claims) {
    std::vector<Claim> out = claims;
    for (Claim & claim : out) claim.citations.clear();
    return out;
}

// ---------------------------------------------------------------------------
// Canonical JSON
// ---------------------------------------------------------------------------

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char c : text) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (u < 0x20u) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                                  static_cast<unsigned>(u));
                    out += buffer;
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

std::string json_string(std::string_view text) {
    return "\"" + json_escape(text) + "\"";
}

std::string json_bool(bool value) { return value ? "true" : "false"; }

std::string json_double(double value) {
    if (!finite(value)) {
        if (value != value) return json_string("NODATA:undefined");
        return json_string(value > 0.0 ? "NODATA:positive-infinity"
                                      : "NODATA:negative-infinity");
    }
    if (value == 0.0) value = 0.0;  // normalize -0
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    // Locale-independent: never let a comma decimal separator leak into the
    // canonical payload (the process may have called setlocale).
    std::string text(buffer);
    for (char & c : text) {
        if (c == ',') c = '.';
    }
    return text;
}

std::string metrics_json(const Metrics & m) {
    std::string out;
    out.reserve(512);
    out += "{";
    out += "\"citation_precision\":" + json_double(m.citation_precision);
    out += ",\"citation_recall\":" + json_double(m.citation_recall);
    out += ",\"citation_coverage\":" + json_double(m.citation_coverage);
    out += ",\"faithfulness_fraction\":" +
           json_double(m.faithfulness_fraction);
    out += ",\"support_fraction\":" + json_double(m.support_fraction);
    out += ",\"contradiction_fraction\":" +
           json_double(m.contradiction_fraction);
    out += ",\"unattributed_fraction\":" +
           json_double(m.unattributed_fraction);
    out += ",\"uncertainty\":" + json_double(m.uncertainty);
    out += ",\"mean_margin\":" + json_double(m.mean_margin);
    out += ",\"claims\":" + std::to_string(m.claims);
    out += ",\"supported\":" + std::to_string(m.supported);
    out += ",\"contradicted\":" + std::to_string(m.contradicted);
    out += ",\"unattributed\":" + std::to_string(m.unattributed);
    out += ",\"cited_claims\":" + std::to_string(m.cited_claims);
    out += ",\"citations\":" + std::to_string(m.citations);
    out += ",\"precise_citations\":" + std::to_string(m.precise_citations);
    out += ",\"missing_citation_claims\":" +
           std::to_string(m.missing_citation_claims);
    out += ",\"hallucinated_claims\":" +
           std::to_string(m.hallucinated_claims);
    out += ",\"conflicts\":" + std::to_string(m.conflicts);
    out += "}";
    return out;
}

std::string config_json(const Config & config) {
    std::string out = "{";
    out += "\"support_threshold\":" + json_double(config.support_threshold);
    out += ",\"conflict_threshold\":" + json_double(config.conflict_threshold);
    out += ",\"control_seed\":" + std::to_string(config.control_seed);
    out += ",\"max_claims\":" + std::to_string(config.max_claims);
    out += ",\"max_evidence\":" + std::to_string(config.max_evidence);
    out += ",\"max_masks\":" + std::to_string(config.max_masks);
    out += ",\"verify_content_hash\":" +
           json_bool(config.verify_content_hash);
    out += ",\"run_controls\":" + json_bool(config.run_controls);
    out += "}";
    return out;
}

std::string claim_attribution_json(const ClaimAttribution & attr) {
    std::string out = "{";
    out += "\"id\":" + json_string(attr.claim_id);
    out += ",\"class\":" + json_string(claim_class_name(attr.cls));
    out += ",\"cited\":" + json_bool(attr.cited);
    out += ",\"has_supporting_evidence\":" +
           json_bool(attr.has_supporting_evidence);
    out += ",\"has_contradicting_evidence\":" +
           json_bool(attr.has_contradicting_evidence);
    out += ",\"missing_citation\":" + json_bool(attr.missing_citation);
    out += ",\"conflict\":" + json_bool(attr.conflict);
    out += ",\"best_support\":" + json_double(attr.best_support);
    out += ",\"best_contradiction\":" + json_double(attr.best_contradiction);
    out += ",\"best_cited_support\":" +
           json_double(attr.best_cited_support);
    out += ",\"best_cited_contradiction\":" +
           json_double(attr.best_cited_contradiction);
    out += ",\"margin\":" + json_double(attr.margin);
    const auto id_array = [](const std::vector<std::string> & ids) {
        std::string text = "[";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i != 0) text += ",";
            text += json_string(ids[i]);
        }
        text += "]";
        return text;
    };
    out += ",\"supporting_evidence\":" + id_array(attr.supporting_evidence);
    out += ",\"contradicting_evidence\":" +
           id_array(attr.contradicting_evidence);
    out += ",\"cited_supporting_evidence\":" +
           id_array(attr.cited_supporting_evidence);
    out += "}";
    return out;
}

std::string pair_json(const PairAttribution & pair) {
    std::string out = "{";
    out += "\"claim_id\":" + json_string(pair.claim_id);
    out += ",\"evidence_id\":" + json_string(pair.evidence_id);
    out += ",\"relation\":" + json_string(relation_name(pair.relation));
    out += ",\"coverage\":" + json_double(pair.coverage);
    out += ",\"strength\":" + json_double(pair.strength);
    out += ",\"cited\":" + json_bool(pair.cited);
    out += ",\"polarity_mismatch\":" + json_bool(pair.polarity_mismatch);
    out += "}";
    return out;
}

std::string influence_json(const Influence & influence) {
    std::string out = "{";
    out += "\"evidence_id\":" + json_string(influence.evidence_id);
    out += ",\"delta\":" + json_double(influence.delta);
    out += ",\"observed\":" + json_bool(influence.observed);
    out += "}";
    return out;
}

std::string report_json(const Report & report) {
    std::string out;
    out.reserve(4096);
    out += "{";
    out += "\"schema\":" + json_string(kReceiptSchema);
    out += ",\"version\":" + std::to_string(kReceiptVersion);
    out += ",\"execution_class\":" + json_string(execution_class());
    out += ",\"scope\":" + json_string(scope_note());
    out += ",\"status\":" + json_string(status_name(report.status));
    out += ",\"status_token\":" +
           json_string(status_token(report.status, report.reason));
    out += ",\"reason\":" + json_string(report.reason);
    out += ",\"config\":" + config_json(report.config);
    out += ",\"inputs\":{";
    out += "\"claims\":" + std::to_string(report.metrics.claims);
    out += ",\"evidence\":" + std::to_string(report.influence.size());
    out += "}";
    out += ",\"metrics\":" + metrics_json(report.metrics);

    out += ",\"claims\":[";
    for (std::size_t i = 0; i < report.claims.size(); ++i) {
        if (i != 0) out += ",";
        out += claim_attribution_json(report.claims[i]);
    }
    out += "]";

    out += ",\"pairs\":[";
    for (std::size_t i = 0; i < report.pairs.size(); ++i) {
        if (i != 0) out += ",";
        out += pair_json(report.pairs[i]);
    }
    out += "]";

    out += ",\"influence\":[";
    for (std::size_t i = 0; i < report.influence.size(); ++i) {
        if (i != 0) out += ",";
        out += influence_json(report.influence[i]);
    }
    out += "]";

    out += ",\"controls\":{";
    out += "\"random_citation\":" + metrics_json(report.controls.random_citation);
    out += ",\"no_citation\":" + metrics_json(report.controls.no_citation);
    out += ",\"faithfulness_delta\":" +
           json_double(report.controls.faithfulness_delta);
    out += "}";

    out += "}";
    return out;
}

void seal(Report & report) {
    report.receipt.version = kReceiptVersion;
    report.receipt.canonical_json = report_json(report);
    report.receipt.sha256 = sha256_hex(report.receipt.canonical_json);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

Report evaluate(const std::vector<Claim> & claims,
                const std::vector<Evidence> & evidence,
                const std::vector<MaskObservation> & masks,
                const Config & config) {
    Report report;
    report.config = config;

    const auto reject = [&report](Status status, const std::string & reason) {
        report.status = status;
        report.reason = reason;
        report.metrics = Metrics{};
        report.claims.clear();
        report.pairs.clear();
        report.influence.clear();
        report.controls = ControlReport{};
        seal(report);
        return report;
    };

    // 1. Config guards.
    if (!finite(config.support_threshold) ||
        !finite(config.conflict_threshold)) {
        return reject(Status::Rejected, "invalid-config-threshold");
    }
    if (config.support_threshold < 0.0 || config.support_threshold > 1.0 ||
        config.conflict_threshold < 0.0 || config.conflict_threshold > 1.0 ||
        config.conflict_threshold > config.support_threshold) {
        return reject(Status::Rejected, "invalid-config-threshold-range");
    }
    if (config.max_claims == 0 || config.max_evidence == 0 ||
        config.max_masks == 0) {
        return reject(Status::Rejected, "invalid-config-bound");
    }
    if (config.max_claims > kMaxClaims ||
        config.max_evidence > kMaxEvidence ||
        config.max_masks > kMaxMasks) {
        return reject(Status::Rejected, "config-bound-too-large");
    }

    // 2. Size guards.
    if (claims.size() > config.max_claims) {
        return reject(Status::Rejected, "too-many-claims");
    }
    if (evidence.size() > config.max_evidence) {
        return reject(Status::Rejected, "too-many-evidence");
    }
    if (masks.size() > config.max_masks) {
        return reject(Status::Rejected, "too-many-masks");
    }

    // 3. Structural validation of claims and evidence.
    std::set<std::string> claim_ids;
    for (const Claim & claim : claims) {
        if (claim.id.empty()) {
            return reject(Status::Rejected, "empty-claim-id");
        }
        if (!claim_ids.insert(claim.id).second) {
            return reject(Status::Rejected, "duplicate-claim-id");
        }
        if (claim.text.empty()) {
            return reject(Status::Rejected, "empty-claim-text");
        }
    }
    std::set<std::string> evidence_ids;
    for (const Evidence & item : evidence) {
        if (item.id.empty()) {
            return reject(Status::Rejected, "empty-evidence-id");
        }
        if (!evidence_ids.insert(item.id).second) {
            return reject(Status::Rejected, "duplicate-evidence-id");
        }
        if (item.text.empty()) {
            return reject(Status::Rejected, "empty-evidence-text");
        }
        if (item.provenance.empty()) {
            return reject(Status::Rejected, "missing-provenance");
        }
        if (!finite(item.reliability)) {
            return reject(Status::Rejected, "nonfinite-reliability");
        }
        if (item.reliability < 0.0 || item.reliability > 1.0) {
            return reject(Status::Rejected, "reliability-range");
        }
        if (config.verify_content_hash && !item.content_sha256.empty()) {
            if (!is_sha256_hex(item.content_sha256)) {
                return reject(Status::Rejected, "malformed-content-hash");
            }
            if (sha256_hex(item.text) != item.content_sha256) {
                return reject(Status::Rejected, "tamper");
            }
        }
    }

    // 4. Typed absence.
    if (claims.empty()) {
        return reject(Status::NoData, "no-claims");
    }
    if (evidence.empty()) {
        return reject(Status::NoData, "no-evidence");
    }

    // 5. Citation matching.
    for (const Claim & claim : claims) {
        std::set<std::string> seen;
        for (const std::string & id : claim.citations) {
            if (id.empty()) {
                return reject(Status::Rejected, "empty-citation");
            }
            if (evidence_ids.count(id) == 0) {
                return reject(Status::Rejected, "unmatched-citation");
            }
            if (!seen.insert(id).second) {
                return reject(Status::Rejected, "duplicate-citation");
            }
        }
    }

    // 6. Masking observation validation.
    std::map<std::string, double> observed_influence;
    {
        std::set<std::string> seen;
        for (const MaskObservation & mask : masks) {
            if (mask.evidence_id.empty()) {
                return reject(Status::Rejected, "empty-mask-evidence");
            }
            if (evidence_ids.count(mask.evidence_id) == 0) {
                return reject(Status::Rejected, "unmatched-mask-evidence");
            }
            if (!seen.insert(mask.evidence_id).second) {
                return reject(Status::Rejected, "duplicate-mask");
            }
            if (!finite(mask.baseline_score) || !finite(mask.masked_score)) {
                return reject(Status::Rejected, "nonfinite-mask-score");
            }
            observed_influence[mask.evidence_id] =
                mask.baseline_score - mask.masked_score;
        }
    }

    // 7. Claim content must be non-empty after stop-word removal so that the
    //    coverage denominator is meaningful.
    for (const Claim & claim : claims) {
        if (analyze_text(claim.text).content.empty()) {
            return reject(Status::Rejected, "empty-claim-content");
        }
    }

    // Canonical order: everything below is independent of input order.
    std::vector<Claim> sorted_claims = claims;
    for (Claim & claim : sorted_claims) {
        std::sort(claim.citations.begin(), claim.citations.end());
    }
    std::sort(sorted_claims.begin(), sorted_claims.end(),
              [](const Claim & a, const Claim & b) { return a.id < b.id; });
    std::vector<Evidence> sorted_evidence = evidence;
    std::sort(sorted_evidence.begin(), sorted_evidence.end(),
              [](const Evidence & a, const Evidence & b) {
                  return a.id < b.id;
              });
    std::vector<TextTokens> evidence_tokens;
    evidence_tokens.reserve(sorted_evidence.size());
    for (const Evidence & item : sorted_evidence) {
        evidence_tokens.push_back(analyze_text(item.text));
    }

    const CoreResult core = attribute_core(sorted_claims, sorted_evidence,
                                           evidence_tokens, config);
    report.status = Status::Ok;
    report.reason = "evaluated";
    report.metrics = core.metrics;
    report.claims = core.claims;
    report.pairs = core.pairs;
    report.influence = compute_influence(sorted_claims, sorted_evidence,
                                         evidence_tokens, observed_influence,
                                         config);

    if (config.run_controls) {
        const CoreResult random_control = attribute_core(
            with_random_citations(sorted_claims, config.control_seed),
            sorted_evidence, evidence_tokens, config);
        const CoreResult no_citation_control =
            attribute_core(with_no_citations(sorted_claims), sorted_evidence,
                           evidence_tokens, config);
        report.controls.random_citation = random_control.metrics;
        report.controls.no_citation = no_citation_control.metrics;
        if (finite(report.metrics.faithfulness_fraction) &&
            finite(random_control.metrics.faithfulness_fraction)) {
            report.controls.faithfulness_delta =
                report.metrics.faithfulness_fraction -
                random_control.metrics.faithfulness_fraction;
        }
    }

    seal(report);
    return report;
}

bool verify_receipt(const Receipt & receipt) noexcept {
    try {
        if (receipt.version != kReceiptVersion) return false;
        if (!is_sha256_hex(receipt.sha256)) return false;
        const std::string marker =
            std::string("\"schema\":\"") + kReceiptSchema + "\"";
        if (receipt.canonical_json.find(marker) == std::string::npos) {
            return false;
        }
        return sha256_hex(receipt.canonical_json) == receipt.sha256;
    } catch (...) {
        return false;
    }
}

}  // namespace attribution
}  // namespace cyber_llama
