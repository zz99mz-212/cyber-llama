// Clean-room deterministic self-consistency / consensus decoding prototype.
// Classical CPU scalar arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/self_consistency.hpp for the contract.

#include "cyber_llama/self_consistency.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace self_consistency {

namespace {

constexpr double kMaxSampleWeight = 1.0e6;
constexpr uint32_t kSha256DigestWords = 8u;

bool finite_d(double v) noexcept { return std::isfinite(v); }

double clamp01(double v) noexcept {
    if (!finite_d(v)) return 0.0;
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

bool in01(double v) noexcept { return finite_d(v) && v >= 0.0 && v <= 1.0; }

char ascii_lower(char c) noexcept {
    if (c >= 'A' && c <= 'Z') return static_cast<char>(c - 'A' + 'a');
    return c;
}

bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' ||
           c == '\v';
}

bool is_alnum_lower(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

std::string ascii_lower_copy(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(ascii_lower(c));
    return out;
}

std::string trim_ws(std::string_view s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && is_ws(s[b])) ++b;
    while (e > b && is_ws(s[e - 1])) --e;
    return std::string(s.substr(b, e - b));
}

std::string collapse_ws(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool pending_space = false;
    bool started = false;
    for (char c : s) {
        if (is_ws(c)) {
            if (started) pending_space = true;
        } else {
            if (pending_space) out.push_back(' ');
            out.push_back(c);
            pending_space = false;
            started = true;
        }
    }
    return out;
}

bool starts_with_ci(std::string_view line, std::string_view prefix) noexcept {
    if (line.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (ascii_lower(line[i]) != ascii_lower(prefix[i])) return false;
    }
    return true;
}

std::string strip_answer_edges(std::string_view input) {
    size_t b = 0;
    size_t e = input.size();
    auto trim_char = [](char c) noexcept {
        return is_ws(c) || c == '"' || c == '\'' || c == '`' || c == '*' ||
               c == '.' || c == ',' || c == ';' || c == ':' || c == '!' ||
               c == '?';
    };
    while (b < e && trim_char(input[b])) ++b;
    while (e > b && trim_char(input[e - 1])) --e;
    return std::string(input.substr(b, e - b));
}

// Canonical decimal: optional sign, digits, optional single '.'. Trims leading
// integer zeros and trailing fractional zeros; -0 becomes 0.
bool canonical_decimal(const std::string & s, std::string & out) {
    if (s.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (s[i] == '+' || s[i] == '-') {
        neg = (s[i] == '-');
        ++i;
    }
    if (i >= s.size()) return false;
    size_t dot = std::string::npos;
    bool any_digit = false;
    for (size_t k = i; k < s.size(); ++k) {
        const char c = s[k];
        if (c >= '0' && c <= '9') {
            any_digit = true;
        } else if (c == '.' && dot == std::string::npos) {
            dot = k;
        } else {
            return false;
        }
    }
    if (!any_digit) return false;
    const size_t int_end = (dot == std::string::npos) ? s.size() : dot;
    std::string int_part = s.substr(i, int_end - i);
    std::string frac_part =
        (dot == std::string::npos) ? std::string() : s.substr(dot + 1);
    size_t nz = 0;
    while (nz + 1 < int_part.size() && int_part[nz] == '0') ++nz;
    int_part = int_part.substr(nz);
    if (int_part.empty()) int_part = "0";
    while (!frac_part.empty() && frac_part.back() == '0') frac_part.pop_back();
    const bool is_zero = (int_part == "0") && frac_part.empty();
    out.clear();
    if (neg && !is_zero) out.push_back('-');
    out += int_part;
    if (!frac_part.empty()) {
        out.push_back('.');
        out += frac_part;
    }
    return true;
}

std::string canonical_key_from_display(const std::string & display) {
    std::string lowered = ascii_lower_copy(display);
    std::string collapsed = collapse_ws(lowered);
    std::string stripped = strip_answer_edges(collapsed);
    // One more collapse/trim pass handles edges exposed by punctuation strip.
    collapsed = collapse_ws(stripped);
    stripped = strip_answer_edges(collapsed);
    std::string dec;
    if (canonical_decimal(stripped, dec)) return dec;
    return stripped;
}

std::vector<std::string> similarity_tokens(const std::string & raw) {
    std::vector<std::string> tokens;
    std::string cur;
    for (char c : raw) {
        const char lc = ascii_lower(c);
        if (is_alnum_lower(lc)) {
            cur.push_back(lc);
        } else if (!cur.empty()) {
            tokens.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) tokens.push_back(cur);
    std::sort(tokens.begin(), tokens.end());
    tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
    return tokens;
}

double jaccard_similarity(const std::vector<std::string> & a,
                          const std::vector<std::string> & b) {
    if (a.empty() && b.empty()) return 1.0;
    if (a.empty() || b.empty()) return 0.0;
    size_t i = 0;
    size_t j = 0;
    size_t inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            ++inter;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    const size_t uni = a.size() + b.size() - inter;
    if (uni == 0) return 0.0;
    return static_cast<double>(inter) / static_cast<double>(uni);
}

std::vector<std::string> normalize_citations(
    const std::vector<std::string> & raw) {
    std::vector<std::string> out;
    out.reserve(raw.size());
    for (const std::string & c : raw) {
        std::string n = normalize_citation(c);
        if (!n.empty()) out.push_back(std::move(n));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

double citation_set_jaccard(const std::vector<std::string> & a,
                            const std::vector<std::string> & b) {
    if (a.empty() && b.empty()) return 1.0;
    if (a.empty() || b.empty()) return 0.0;
    size_t i = 0;
    size_t j = 0;
    size_t inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            ++inter;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    const size_t uni = a.size() + b.size() - inter;
    if (uni == 0) return 0.0;
    return static_cast<double>(inter) / static_cast<double>(uni);
}

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex ---------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0u) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0;
        if (buffer_len_ > 0u) {
            const size_t need = 64u - buffer_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buffer_ + buffer_len_, data, take);
            buffer_len_ += take;
            offset += take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0u;
            }
        }
        while (offset + 64u <= len) {
            transform(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            const size_t rem = len - offset;
            std::memcpy(buffer_, data + offset, rem);
            buffer_len_ = rem;
        }
    }

    std::string hex_digest() {
        const uint64_t total_bits = total_bytes_ * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1u);
        const uint8_t zero = 0x00u;
        while (buffer_len_ != 56u) update(&zero, 1u);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[7 - i] = static_cast<uint8_t>((total_bits >> (8 * i)) & 0xffu);
        }
        // Append final length without altering total_bytes_ (already saved).
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0u;
        static const char * hex = "0123456789abcdef";
        std::string out;
        out.reserve(64u);
        for (uint32_t w : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(hex[(w >> shift) & 0xfu]);
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void reset() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        total_bytes_ = 0u;
        buffer_len_ = 0u;
        std::memset(buffer_, 0, sizeof(buffer_));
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
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 =
                rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 =
                rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 =
                rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 =
                rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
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

    uint32_t state_[kSha256DigestWords];
    uint64_t total_bytes_;
    uint8_t buffer_[64];
    size_t buffer_len_;
};

std::string format_double(double v) {
    if (!finite_d(v)) return "0";
    if (v == 0.0) return "0";
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), "%.17g", v);
    if (n <= 0) return "0";
    std::string s(buf, static_cast<size_t>(n));
    for (char & c : s) {
        if (c == ',') c = '.';
    }
    return s;
}

void append_json_string(std::string & out, std::string_view s) {
    out.push_back('"');
    static const char * hex = "0123456789abcdef";
    for (unsigned char c : s) {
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
                out += "\\u00";
                out.push_back(hex[(c >> 4) & 0xfu]);
                out.push_back(hex[c & 0xfu]);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
}

void append_json_bool(std::string & out, bool v) { out += (v ? "true" : "false"); }

void append_json_u64(std::string & out, uint64_t v) {
    out += std::to_string(v);
}

void append_json_double(std::string & out, double v) {
    out += format_double(v);
}

void append_json_string_array(std::string & out,
                              const std::vector<std::string> & items) {
    out.push_back('[');
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0u) out.push_back(',');
        append_json_string(out, items[i]);
    }
    out.push_back(']');
}

bool valid_mode(VotingMode mode) noexcept {
    return mode == VotingMode::Majority || mode == VotingMode::Weighted ||
           mode == VotingMode::VerifierWeighted;
}

std::string tie_rank_for(uint64_t seed, const std::string & key) {
    const std::string material = std::to_string(seed) + ":" + key;
    return sha256_hex(material).substr(0u, 16u);
}

bool validate_config(const Config & c) noexcept {
    if (!valid_mode(c.mode)) return false;
    if (!finite_d(c.tie_epsilon) || c.tie_epsilon < 0.0) return false;
    if (!in01(c.min_agreement) || !in01(c.min_margin) ||
        !in01(c.min_confidence)) {
        return false;
    }
    if (!finite_d(c.verifier_gain) || c.verifier_gain < 0.0 ||
        c.verifier_gain > 100.0) {
        return false;
    }
    if (!finite_d(c.verifier_floor_factor) ||
        c.verifier_floor_factor <= 0.0 || c.verifier_floor_factor > 1.0) {
        return false;
    }
    if (!finite_d(c.dedup_similarity) || c.dedup_similarity <= 0.0 ||
        c.dedup_similarity > 1.0) {
        return false;
    }
    if (!finite_d(c.duplicate_weight_factor) ||
        c.duplicate_weight_factor < 0.0 || c.duplicate_weight_factor > 1.0) {
        return false;
    }
    if (c.max_candidates < 1u || c.max_candidates > kHardMaxCandidates) {
        return false;
    }
    if (c.budget.max_samples < 1u ||
        c.budget.max_samples > kHardMaxCandidates) {
        return false;
    }
    if (!finite_d(c.budget.max_cost) || c.budget.max_cost < 0.0) return false;
    if (c.budget.early_stop_min_samples < 1u ||
        c.budget.early_stop_min_samples > kHardMaxCandidates) {
        return false;
    }
    if (!in01(c.budget.early_stop_agreement) ||
        !in01(c.budget.early_stop_margin)) {
        return false;
    }
    if (!finite_d(c.calibration.slope) || c.calibration.slope <= 0.0 ||
        !finite_d(c.calibration.bias)) {
        return false;
    }
    return true;
}

// Numeric fail-closed validation over ALL candidates (not only budgeted ones).
bool validate_candidate_numbers(const Candidate & c, Status & status) noexcept {
    if (!finite_d(c.sample_weight)) {
        status = Status::NoDataNonFinite;
        return false;
    }
    if (c.sample_weight <= 0.0 || c.sample_weight > kMaxSampleWeight) {
        status = Status::NoDataOutOfRange;
        return false;
    }
    if (!finite_d(c.cost)) {
        status = Status::NoDataNonFinite;
        return false;
    }
    if (c.cost < 0.0) {
        status = Status::NoDataOutOfRange;
        return false;
    }
    if (!finite_d(c.verifier_score)) {
        status = Status::NoDataNonFinite;
        return false;
    }
    if (c.verifier_present && !in01(c.verifier_score)) {
        status = Status::NoDataOutOfRange;
        return false;
    }
    return true;
}

bool validate_candidate_shape(const Candidate & c) noexcept {
    if (c.raw_text.size() > kHardMaxRawBytes) return false;
    if (c.sample_id.size() > kMaxIdBytes) return false;
    if (c.producer_id.size() > kMaxIdBytes) return false;
    if (c.verifier_id.size() > kMaxIdBytes) return false;
    if (c.citations.size() > kHardMaxCitationsPerCandidate) return false;
    for (const std::string & cit : c.citations) {
        if (cit.size() > kMaxCitationBytes) return false;
    }
    return true;
}

bool is_independent_verifier(const Candidate & c) noexcept {
    return c.verifier_present && !c.verifier_id.empty() &&
           c.verifier_id != c.producer_id;
}

double verifier_factor(const Config & cfg, const Candidate & c) noexcept {
    if (!is_independent_verifier(c)) return 1.0;
    double factor =
        1.0 + cfg.verifier_gain * (clamp01(c.verifier_score) - 0.5);
    if (!(factor > cfg.verifier_floor_factor)) {
        factor = cfg.verifier_floor_factor;
    }
    return factor;
}

struct Accepted {
    size_t input_index = 0u;
    std::string answer_key;
    std::string display;
    std::string sample_id;
    std::vector<std::string> citations;
    std::vector<std::string> raw_tokens;
    double weight = 1.0;
    bool verifier_independent = false;
    double verifier_score = 0.0;
    uint32_t tokens = 0u;
    double cost = 0.0;
};

struct AggCluster {
    std::string key;
    std::string display;
    uint32_t first_index = 0u;
    std::vector<size_t> members;
    double weight = 0.0;
    double verifier_weight_sum = 0.0;
    double verifier_score_weighted_sum = 0.0;
};

void finalize_receipt(Receipt & r) {
    r.reason = status_token(r.status);
    r.receipt_sha256 = compute_receipt_sha256(r);
}

// Find cluster index for key, creating it if absent. Deterministic linear scan
// bounded by kHardMaxCandidates.
size_t find_or_add_cluster(std::vector<AggCluster> & clusters,
                           const Accepted & rec) {
    for (size_t i = 0; i < clusters.size(); ++i) {
        if (clusters[i].key == rec.answer_key) return i;
    }
    AggCluster c;
    c.key = rec.answer_key;
    c.display = rec.display;
    c.first_index = static_cast<uint32_t>(rec.input_index);
    clusters.push_back(std::move(c));
    return clusters.size() - 1u;
}

void accumulated_confidences(const std::vector<Accepted> & accepted,
                             double & top_share, double & margin_out) {
    std::vector<std::pair<std::string, double>> weights;
    double total = 0.0;
    for (const Accepted & rec : accepted) {
        bool found = false;
        for (auto & kv : weights) {
            if (kv.first == rec.answer_key) {
                kv.second += rec.weight;
                found = true;
                break;
            }
        }
        if (!found) weights.emplace_back(rec.answer_key, rec.weight);
        total += rec.weight;
    }
    double top = 0.0;
    double second = 0.0;
    for (const auto & kv : weights) {
        if (kv.second > top) {
            second = top;
            top = kv.second;
        } else if (kv.second > second) {
            second = kv.second;
        }
    }
    if (!(total > 0.0) || !finite_d(total)) {
        top_share = 0.0;
        margin_out = 0.0;
        return;
    }
    top_share = clamp01(top / total);
    margin_out = clamp01((top - second) / total);
}

struct BuildResult {
    Status status = Status::NoDataNoValidAnswers;
    bool verifier_guard_failed = false;
    std::vector<Cluster> clusters;
    double total_weight = 0.0;
    double winner_weight = 0.0;
    double agreement = 0.0;
    double margin = 0.0;
    double raw_confidence = 0.0;
    double confidence = 0.0;
    double citation_agreement = 0.0;
    bool has_citations = false;
    std::string answer;
    std::string display;
    std::vector<std::string> citations;
    bool top_verifier_present = false;
    double top_verifier_score = 0.0;
};

BuildResult aggregate_consensus(const Config & cfg,
                                const std::vector<Accepted> & accepted,
                                uint32_t verifier_used_count,
                                uint32_t non_independent_ignored) {
    BuildResult br;
    std::vector<AggCluster> agg;
    for (size_t i = 0; i < accepted.size(); ++i) {
        const size_t idx = find_or_add_cluster(agg, accepted[i]);
        AggCluster & ac = agg[idx];
        ac.members.push_back(i);
        ac.weight += accepted[i].weight;
        if (accepted[i].verifier_independent) {
            ac.verifier_weight_sum += accepted[i].weight;
            ac.verifier_score_weighted_sum +=
                accepted[i].weight * clamp01(accepted[i].verifier_score);
        }
    }

    double total = 0.0;
    for (const AggCluster & ac : agg) total += ac.weight;
    if (!(total > 0.0) || !finite_d(total)) {
        br.status = Status::NoDataNoValidAnswers;
        return br;
    }
    br.total_weight = total;

    struct Sortable {
        Cluster cluster;
        double verifier_weight_sum = 0.0;
        double verifier_score_weighted_sum = 0.0;
    };
    std::vector<Sortable> sortables;
    sortables.reserve(agg.size());
    for (const AggCluster & ac : agg) {
        Cluster cl;
        cl.answer_key = ac.key;
        cl.display_answer = ac.display;
        cl.vote_weight = ac.weight;
        cl.share = clamp01(ac.weight / total);
        cl.raw_members = static_cast<uint32_t>(ac.members.size());
        cl.first_index = ac.first_index;
        cl.tie_rank = tie_rank_for(cfg.seed, ac.key);

        // Citation support weighted by member weight.
        std::vector<std::pair<std::string, double>> cit_support;
        bool any_member_citations = false;
        for (size_t mi : ac.members) {
            const Accepted & rec = accepted[mi];
            if (!rec.citations.empty()) any_member_citations = true;
            for (const std::string & cit : rec.citations) {
                bool found = false;
                for (auto & kv : cit_support) {
                    if (kv.first == cit) {
                        kv.second += rec.weight;
                        found = true;
                        break;
                    }
                }
                if (!found) cit_support.emplace_back(cit, rec.weight);
            }
        }
        for (const auto & kv : cit_support) {
            if (kv.second + 1e-12 >= 0.5 * ac.weight) {
                cl.citations.push_back(kv.first);
            }
        }
        std::sort(cl.citations.begin(), cl.citations.end());
        cl.citations.erase(std::unique(cl.citations.begin(), cl.citations.end()),
                           cl.citations.end());
        cl.has_citations = !cl.citations.empty();
        if (!cl.has_citations && !any_member_citations) {
            cl.citation_agreement = 1.0;
        } else {
            double csum = 0.0;
            for (size_t mi : ac.members) {
                const Accepted & rec = accepted[mi];
                csum += rec.weight *
                        citation_set_jaccard(rec.citations, cl.citations);
            }
            cl.citation_agreement = clamp01(csum / ac.weight);
        }
        if (ac.verifier_weight_sum > 0.0) {
            cl.mean_verifier_score =
                clamp01(ac.verifier_score_weighted_sum /
                        ac.verifier_weight_sum);
        } else {
            cl.mean_verifier_score = 0.0;
        }

        Sortable s;
        s.cluster = std::move(cl);
        s.verifier_weight_sum = ac.verifier_weight_sum;
        s.verifier_score_weighted_sum = ac.verifier_score_weighted_sum;
        sortables.push_back(std::move(s));
    }

    std::sort(sortables.begin(), sortables.end(),
              [](const Sortable & a, const Sortable & b) {
                  if (a.cluster.vote_weight != b.cluster.vote_weight) {
                      return a.cluster.vote_weight > b.cluster.vote_weight;
                  }
                  if (a.cluster.tie_rank != b.cluster.tie_rank) {
                      return a.cluster.tie_rank < b.cluster.tie_rank;
                  }
                  return a.cluster.answer_key < b.cluster.answer_key;
              });

    br.clusters.reserve(sortables.size());
    for (const Sortable & s : sortables) br.clusters.push_back(s.cluster);
    const Cluster & top = br.clusters.front();
    const double second_share =
        br.clusters.size() > 1u ? br.clusters[1].share : 0.0;
    br.winner_weight = top.vote_weight;
    br.agreement = top.share;
    br.margin = clamp01(top.share - second_share);
    br.citation_agreement = top.citation_agreement;
    br.has_citations = top.has_citations;
    br.answer = top.answer_key;
    br.display = top.display_answer;
    br.citations = top.citations;
    br.top_verifier_present = sortables.front().verifier_weight_sum > 0.0;
    br.top_verifier_score = top.mean_verifier_score;

    const double citation_component =
        top.has_citations ? top.citation_agreement : 0.5;
    double verifier_component = 0.5;
    if (br.top_verifier_present) {
        verifier_component = clamp01(br.top_verifier_score);
    }
    br.raw_confidence = clamp01(0.60 * br.agreement + 0.20 * br.margin +
                                0.10 * citation_component +
                                0.10 * verifier_component);
    br.confidence = calibrate_confidence(br.raw_confidence, cfg.calibration);

    // Fail-closed verifier independence guard for verifier-weighted mode.
    if (cfg.mode == VotingMode::VerifierWeighted &&
        cfg.require_independent_verifier && verifier_used_count == 0u) {
        br.verifier_guard_failed = true;
        br.status = (non_independent_ignored > 0u)
                        ? Status::NoDataVerifierNotIndependent
                        : Status::NoDataVerifierAbsent;
        return br;
    }

    if (br.clusters.size() > 1u &&
        std::fabs(br.clusters[0].vote_weight - br.clusters[1].vote_weight) <=
            cfg.tie_epsilon) {
        br.status = Status::AbstainTie;
        return br;
    }
    if (cfg.min_agreement > 0.0 &&
        br.agreement + cfg.tie_epsilon < cfg.min_agreement) {
        br.status = Status::AbstainLowAgreement;
        return br;
    }
    if (cfg.min_margin > 0.0 &&
        br.margin + cfg.tie_epsilon < cfg.min_margin) {
        br.status = Status::AbstainLowMargin;
        return br;
    }
    if (cfg.require_evidence && !top.has_citations) {
        br.status = Status::NoDataEvidenceAbsent;
        return br;
    }
    if (cfg.min_confidence > 0.0 &&
        br.confidence + cfg.tie_epsilon < cfg.min_confidence) {
        br.status = Status::AbstainLowConfidence;
        return br;
    }
    br.status = Status::Ok;
    return br;
}

void populate_receipt_from_build(Receipt & r, const BuildResult & br,
                                 bool calibration_enabled) {
    r.status = br.status;
    r.clusters = br.clusters;
    r.total_weight = br.total_weight;
    r.winner_weight = br.winner_weight;
    r.agreement = br.agreement;
    r.margin = br.margin;
    r.raw_confidence = br.raw_confidence;
    r.confidence = br.confidence;
    r.confidence_calibrated = calibration_enabled;
    r.citation_agreement = br.citation_agreement;
    r.has_citations = br.has_citations;
    if (br.status == Status::Ok) {
        r.has_answer = true;
        r.answer = br.answer;
        r.display_answer = br.display;
        r.citations = br.citations;
    } else {
        r.has_answer = false;
        r.answer.clear();
        r.display_answer.clear();
        r.citations.clear();
        r.has_citations = false;
        if (status_is_nodata(br.status)) {
            r.raw_confidence = 0.0;
            r.confidence = 0.0;
            r.confidence_calibrated = false;
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Public names / labels
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic clean-room prototype: classical CPU scalar consensus "
           "decoding; no quantum speedup and no live-model accuracy claim";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "ok";
    case Status::AbstainTie: return "abstain_tie";
    case Status::AbstainLowAgreement: return "abstain_low_agreement";
    case Status::AbstainLowMargin: return "abstain_low_margin";
    case Status::AbstainLowConfidence: return "abstain_low_confidence";
    case Status::NoDataEmptyCandidates: return "nodata_empty_candidates";
    case Status::NoDataInvalidConfig: return "nodata_invalid_config";
    case Status::NoDataNonFinite: return "nodata_non_finite";
    case Status::NoDataOutOfRange: return "nodata_out_of_range";
    case Status::NoDataNoValidAnswers: return "nodata_no_valid_answers";
    case Status::NoDataBudgetExhausted: return "nodata_budget_exhausted";
    case Status::NoDataVerifierAbsent: return "nodata_verifier_absent";
    case Status::NoDataVerifierNotIndependent:
        return "nodata_verifier_not_independent";
    case Status::NoDataEvidenceAbsent: return "nodata_evidence_absent";
    default: return "unknown";
    }
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::AbstainTie: return "ABSTAIN:tie";
    case Status::AbstainLowAgreement: return "ABSTAIN:low-agreement";
    case Status::AbstainLowMargin: return "ABSTAIN:low-margin";
    case Status::AbstainLowConfidence: return "ABSTAIN:low-confidence";
    case Status::NoDataEmptyCandidates: return "NODATA:empty-candidates";
    case Status::NoDataInvalidConfig: return "NODATA:invalid-config";
    case Status::NoDataNonFinite: return "NODATA:non-finite";
    case Status::NoDataOutOfRange: return "NODATA:out-of-range";
    case Status::NoDataNoValidAnswers: return "NODATA:no-valid-answers";
    case Status::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
    case Status::NoDataVerifierAbsent: return "NODATA:verifier-absent";
    case Status::NoDataVerifierNotIndependent:
        return "NODATA:verifier-not-independent";
    case Status::NoDataEvidenceAbsent: return "NODATA:evidence-absent";
    default: return "NODATA:unknown";
    }
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }
bool status_is_abstain(Status status) noexcept {
    return status == Status::AbstainTie ||
           status == Status::AbstainLowAgreement ||
           status == Status::AbstainLowMargin ||
           status == Status::AbstainLowConfidence;
}
bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0;
}

const char * voting_mode_name(VotingMode mode) noexcept {
    switch (mode) {
    case VotingMode::Majority: return "majority";
    case VotingMode::Weighted: return "weighted";
    case VotingMode::VerifierWeighted: return "verifier_weighted";
    default: return "unknown";
    }
}

// ---------------------------------------------------------------------------
// Extraction / normalization / hashing
// ---------------------------------------------------------------------------

Extraction extract_answer(std::string_view raw_text) {
    Extraction ex;
    ex.reason = "NODATA:empty-answer";
    if (raw_text.size() > kHardMaxRawBytes) {
        ex.reason = "NODATA:raw-too-large";
        return ex;
    }
    for (char c : raw_text) {
        if (c == '\0') {
            ex.reason = "NODATA:invalid-bytes";
            return ex;
        }
    }

    static const char * prefixes[] = {"final answer:", "answer:", "final:",
                                      "result:"};
    std::string chosen;
    bool explicit_found = false;

    size_t line_start = 0;
    std::string last_nonempty;
    while (line_start <= raw_text.size()) {
        size_t line_end = raw_text.find('\n', line_start);
        if (line_end == std::string_view::npos) line_end = raw_text.size();
        std::string_view line = raw_text.substr(line_start, line_end - line_start);
        std::string trimmed = trim_ws(line);
        if (!trimmed.empty()) {
            last_nonempty = trimmed;
            for (const char * p : prefixes) {
                const std::string_view pv(p);
                if (starts_with_ci(trimmed, pv)) {
                    std::string after = trim_ws(
                        std::string_view(trimmed).substr(pv.size()));
                    if (!after.empty()) {
                        chosen = std::move(after);
                        explicit_found = true;
                    }
                    break;
                }
            }
        }
        if (line_end == raw_text.size()) break;
        line_start = line_end + 1u;
    }

    if (!explicit_found) chosen = last_nonempty;
    const std::string display = collapse_ws(chosen);
    if (display.empty()) {
        ex.reason = "NODATA:empty-answer";
        return ex;
    }
    const std::string key = canonical_key_from_display(display);
    if (key.empty()) {
        ex.reason = "NODATA:empty-answer";
        return ex;
    }
    if (key.size() > kMaxAnswerBytes) {
        ex.reason = "NODATA:answer-too-large";
        return ex;
    }
    ex.ok = true;
    ex.key = key;
    ex.display = display;
    ex.reason = "OK:extracted";
    return ex;
}

std::string normalize_answer(std::string_view raw_answer) {
    if (raw_answer.size() > kHardMaxRawBytes) return std::string();
    const std::string display = collapse_ws(raw_answer);
    if (display.empty()) return std::string();
    std::string key = canonical_key_from_display(display);
    if (key.size() > kMaxAnswerBytes) return std::string();
    return key;
}

std::string normalize_citation(std::string_view raw_citation) {
    if (raw_citation.empty()) return std::string();
    std::string s = trim_ws(raw_citation);
    if (s.empty()) return std::string();
    s = ascii_lower_copy(s);
    s = collapse_ws(s);
    while (!s.empty() && s.back() == '/') s.pop_back();
    s = trim_ws(s);
    if (s.size() > kMaxCitationBytes) return std::string();
    return s;
}

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.hex_digest();
}

double calibrate_confidence(double raw_confidence,
                            const CalibrationConfig & calibration) {
    if (!finite_d(raw_confidence)) return 0.0;
    const double raw = clamp01(raw_confidence);
    if (!calibration.enabled) return raw;
    if (!finite_d(calibration.slope) || calibration.slope <= 0.0 ||
        !finite_d(calibration.bias)) {
        return raw;
    }
    double z = calibration.slope * (raw - 0.5) + calibration.bias;
    if (z > 60.0) z = 60.0;
    if (z < -60.0) z = -60.0;
    const double p = 1.0 / (1.0 + std::exp(-z));
    if (!finite_d(p)) return z > 0.0 ? 1.0 : 0.0;
    return clamp01(p);
}

std::string compute_input_sha256(const Input & input, std::string_view control) {
    const Config & c = input.config;
    std::string s;
    s.reserve(256u + input.candidates.size() * 128u);
    s += "{\"schema\":\"cyber_llama.self_consistency.input.v1\",\"control\":";
    append_json_string(s, control);
    s += ",\"config\":{\"mode\":";
    append_json_string(s, voting_mode_name(c.mode));
    s += ",\"seed\":";
    append_json_u64(s, c.seed);
    s += ",\"tie_epsilon\":";
    append_json_double(s, c.tie_epsilon);
    s += ",\"min_agreement\":";
    append_json_double(s, c.min_agreement);
    s += ",\"min_margin\":";
    append_json_double(s, c.min_margin);
    s += ",\"min_confidence\":";
    append_json_double(s, c.min_confidence);
    s += ",\"require_independent_verifier\":";
    append_json_bool(s, c.require_independent_verifier);
    s += ",\"require_evidence\":";
    append_json_bool(s, c.require_evidence);
    s += ",\"verifier_gain\":";
    append_json_double(s, c.verifier_gain);
    s += ",\"verifier_floor_factor\":";
    append_json_double(s, c.verifier_floor_factor);
    s += ",\"dedup_similarity\":";
    append_json_double(s, c.dedup_similarity);
    s += ",\"duplicate_weight_factor\":";
    append_json_double(s, c.duplicate_weight_factor);
    s += ",\"max_candidates\":";
    append_json_u64(s, c.max_candidates);
    s += ",\"budget\":{\"max_samples\":";
    append_json_u64(s, c.budget.max_samples);
    s += ",\"max_tokens\":";
    append_json_u64(s, c.budget.max_tokens);
    s += ",\"max_cost\":";
    append_json_double(s, c.budget.max_cost);
    s += ",\"early_stop\":";
    append_json_bool(s, c.budget.early_stop);
    s += ",\"early_stop_min_samples\":";
    append_json_u64(s, c.budget.early_stop_min_samples);
    s += ",\"early_stop_agreement\":";
    append_json_double(s, c.budget.early_stop_agreement);
    s += ",\"early_stop_margin\":";
    append_json_double(s, c.budget.early_stop_margin);
    s += "},\"calibration\":{\"enabled\":";
    append_json_bool(s, c.calibration.enabled);
    s += ",\"slope\":";
    append_json_double(s, c.calibration.slope);
    s += ",\"bias\":";
    append_json_double(s, c.calibration.bias);
    s += "}},\"candidates\":[";
    for (size_t i = 0; i < input.candidates.size(); ++i) {
        const Candidate & cand = input.candidates[i];
        if (i > 0u) s.push_back(',');
        s += "{\"raw_text\":";
        append_json_string(s, cand.raw_text);
        s += ",\"sample_id\":";
        append_json_string(s, cand.sample_id);
        s += ",\"producer_id\":";
        append_json_string(s, cand.producer_id);
        s += ",\"verifier_id\":";
        append_json_string(s, cand.verifier_id);
        s += ",\"verifier_present\":";
        append_json_bool(s, cand.verifier_present);
        s += ",\"verifier_score\":";
        append_json_double(s, cand.verifier_score);
        s += ",\"sample_weight\":";
        append_json_double(s, cand.sample_weight);
        s += ",\"citations\":";
        append_json_string_array(s, cand.citations);
        s += ",\"tokens\":";
        append_json_u64(s, cand.tokens);
        s += ",\"cost\":";
        append_json_double(s, cand.cost);
        s.push_back('}');
    }
    s += "]}";
    return sha256_hex(s);
}

// ---------------------------------------------------------------------------
// Consensus decoding
// ---------------------------------------------------------------------------

Receipt decode(const Input & input) {
    Receipt r;
    r.synthetic = true;
    r.execution_class = execution_class();
    r.control = "consensus";
    r.mode = input.config.mode;
    r.seed = input.config.seed;
    r.input_sha256 = compute_input_sha256(input, r.control);

    if (!validate_config(input.config)) {
        r.status = Status::NoDataInvalidConfig;
        r.stop_reason = "NODATA:invalid-config";
        finalize_receipt(r);
        return r;
    }
    if (input.candidates.empty()) {
        r.status = Status::NoDataEmptyCandidates;
        r.stop_reason = "NODATA:empty-candidates";
        finalize_receipt(r);
        return r;
    }
    if (input.candidates.size() > kHardMaxCandidates) {
        r.status = Status::NoDataOutOfRange;
        r.stop_reason = "NODATA:too-many-candidates";
        finalize_receipt(r);
        return r;
    }
    for (const Candidate & cand : input.candidates) {
        Status num_status = Status::Ok;
        if (!validate_candidate_numbers(cand, num_status)) {
            r.status = num_status;
            r.stop_reason = status_token(num_status);
            finalize_receipt(r);
            return r;
        }
    }

    const Config & cfg = input.config;
    std::vector<Accepted> accepted;
    accepted.reserve(std::min<size_t>(input.candidates.size(),
                                      cfg.budget.max_samples));
    std::vector<std::string> seen_sample_ids;
    uint32_t verifier_used = 0u;
    uint32_t non_independent = 0u;
    bool budget_stopped = false;
    bool early_stopped = false;
    std::string stop_reason = "OK:complete";

    for (size_t i = 0; i < input.candidates.size(); ++i) {
        const Candidate & cand = input.candidates[i];
        ++r.considered;

        if (r.evaluated >= cfg.budget.max_samples) {
            budget_stopped = true;
            stop_reason = "OK:budget-max-samples";
            break;
        }
        if (r.considered > cfg.max_candidates) {
            budget_stopped = true;
            stop_reason = "OK:budget-max-candidates";
            break;
        }
        if (cfg.budget.max_tokens > 0u &&
            static_cast<uint64_t>(r.tokens_used) + cand.tokens >
                static_cast<uint64_t>(cfg.budget.max_tokens)) {
            budget_stopped = true;
            stop_reason = "OK:budget-max-tokens";
            break;
        }
        if (cfg.budget.max_cost > 0.0 &&
            r.cost_used + cand.cost > cfg.budget.max_cost + 1e-12) {
            budget_stopped = true;
            stop_reason = "OK:budget-max-cost";
            break;
        }

        ++r.evaluated;
        r.tokens_used += cand.tokens;
        r.cost_used += cand.cost;

        if (!validate_candidate_shape(cand)) {
            ++r.invalid;
            continue;
        }
        const Extraction ex = extract_answer(cand.raw_text);
        if (!ex.ok) {
            ++r.invalid;
            continue;
        }
        const std::vector<std::string> cits =
            normalize_citations(cand.citations);
        const std::vector<std::string> raw_tokens =
            similarity_tokens(cand.raw_text);

        if (!cand.sample_id.empty()) {
            bool dup_id = false;
            for (const std::string & sid : seen_sample_ids) {
                if (sid == cand.sample_id) {
                    dup_id = true;
                    break;
                }
            }
            if (dup_id) {
                ++r.duplicates_dropped;
                continue;
            }
        }

        bool dropped_dup = false;
        double weight = 1.0;
        if (cfg.mode == VotingMode::Weighted) {
            weight = cand.sample_weight;
        } else if (cfg.mode == VotingMode::VerifierWeighted) {
            weight = cand.sample_weight * verifier_factor(cfg, cand);
        }

        for (const Accepted & prev : accepted) {
            if (prev.answer_key != ex.key) continue;
            if (prev.citations != cits) continue;
            const double sim = jaccard_similarity(raw_tokens, prev.raw_tokens);
            if (sim + 1e-12 >= cfg.dedup_similarity) {
                if (cfg.duplicate_weight_factor <= 0.0) {
                    dropped_dup = true;
                } else {
                    weight *= cfg.duplicate_weight_factor;
                    ++r.duplicates_penalized;
                }
                break;
            }
        }
        if (dropped_dup) {
            ++r.duplicates_dropped;
            continue;
        }
        if (!cand.sample_id.empty()) seen_sample_ids.push_back(cand.sample_id);
        if (!finite_d(weight) || weight <= 0.0) {
            ++r.invalid;
            continue;
        }
        if (is_independent_verifier(cand)) {
            ++verifier_used;
        } else if (cand.verifier_present) {
            ++non_independent;
        }

        Accepted rec;
        rec.input_index = i;
        rec.answer_key = ex.key;
        rec.display = ex.display;
        rec.sample_id = cand.sample_id;
        rec.citations = cits;
        rec.raw_tokens = raw_tokens;
        rec.weight = weight;
        rec.verifier_independent = is_independent_verifier(cand);
        rec.verifier_score = cand.verifier_score;
        rec.tokens = cand.tokens;
        rec.cost = cand.cost;
        accepted.push_back(std::move(rec));
        ++r.accepted;

        if (cfg.budget.early_stop &&
            r.accepted >= cfg.budget.early_stop_min_samples) {
            double top_share = 0.0;
            double margin_now = 0.0;
            accumulated_confidences(accepted, top_share, margin_now);
            if (top_share + 1e-12 >= cfg.budget.early_stop_agreement &&
                margin_now + 1e-12 >= cfg.budget.early_stop_margin) {
                early_stopped = true;
                stop_reason = "OK:early-stop-agreement";
                break;
            }
        }
    }

    r.budget_stopped = budget_stopped;
    r.early_stopped = early_stopped;
    r.stop_reason = stop_reason;
    r.verifier_used_count = verifier_used;
    r.non_independent_verifiers_ignored = non_independent;

    if (accepted.empty()) {
        r.status = budget_stopped ? Status::NoDataBudgetExhausted
                                  : Status::NoDataNoValidAnswers;
        finalize_receipt(r);
        return r;
    }

    const BuildResult br =
        aggregate_consensus(cfg, accepted, verifier_used, non_independent);
    populate_receipt_from_build(r, br, cfg.calibration.enabled);
    finalize_receipt(r);
    return r;
}

// ---------------------------------------------------------------------------
// Matched single-sample / greedy control
// ---------------------------------------------------------------------------

Receipt run_single_sample_greedy(const Input & input) {
    Receipt r;
    r.synthetic = true;
    r.execution_class = execution_class();
    r.control = "single-sample-greedy";
    r.mode = input.config.mode;
    r.seed = input.config.seed;
    r.input_sha256 = compute_input_sha256(input, r.control);

    if (!validate_config(input.config)) {
        r.status = Status::NoDataInvalidConfig;
        r.stop_reason = "NODATA:invalid-config";
        finalize_receipt(r);
        return r;
    }
    if (input.candidates.empty()) {
        r.status = Status::NoDataEmptyCandidates;
        r.stop_reason = "NODATA:empty-candidates";
        finalize_receipt(r);
        return r;
    }
    if (input.candidates.size() > kHardMaxCandidates) {
        r.status = Status::NoDataOutOfRange;
        r.stop_reason = "NODATA:too-many-candidates";
        finalize_receipt(r);
        return r;
    }
    for (const Candidate & cand : input.candidates) {
        Status num_status = Status::Ok;
        if (!validate_candidate_numbers(cand, num_status)) {
            r.status = num_status;
            r.stop_reason = status_token(num_status);
            finalize_receipt(r);
            return r;
        }
    }

    const Config & cfg = input.config;
    bool budget_stopped = false;
    uint32_t verifier_used = 0u;
    uint32_t non_independent = 0u;
    std::string stop_reason = "OK:single-sample";
    bool got = false;
    Accepted chosen;

    for (size_t i = 0; i < input.candidates.size(); ++i) {
        const Candidate & cand = input.candidates[i];
        ++r.considered;
        if (r.considered > cfg.max_candidates) {
            budget_stopped = true;
            stop_reason = "OK:budget-max-candidates";
            break;
        }
        if (cfg.budget.max_tokens > 0u &&
            static_cast<uint64_t>(r.tokens_used) + cand.tokens >
                static_cast<uint64_t>(cfg.budget.max_tokens)) {
            budget_stopped = true;
            stop_reason = "OK:budget-max-tokens";
            break;
        }
        if (cfg.budget.max_cost > 0.0 &&
            r.cost_used + cand.cost > cfg.budget.max_cost + 1e-12) {
            budget_stopped = true;
            stop_reason = "OK:budget-max-cost";
            break;
        }
        ++r.evaluated;
        r.tokens_used += cand.tokens;
        r.cost_used += cand.cost;

        if (!validate_candidate_shape(cand)) {
            ++r.invalid;
            continue;
        }
        const Extraction ex = extract_answer(cand.raw_text);
        if (!ex.ok) {
            ++r.invalid;
            continue;
        }
        if (is_independent_verifier(cand)) {
            ++verifier_used;
        } else if (cand.verifier_present) {
            ++non_independent;
        }
        double weight = 1.0;
        if (cfg.mode == VotingMode::Weighted) {
            weight = cand.sample_weight;
        } else if (cfg.mode == VotingMode::VerifierWeighted) {
            weight = cand.sample_weight * verifier_factor(cfg, cand);
        }
        if (!finite_d(weight) || weight <= 0.0) {
            ++r.invalid;
            continue;
        }
        chosen.input_index = i;
        chosen.answer_key = ex.key;
        chosen.display = ex.display;
        chosen.sample_id = cand.sample_id;
        chosen.citations = normalize_citations(cand.citations);
        chosen.raw_tokens = similarity_tokens(cand.raw_text);
        chosen.weight = weight;
        chosen.verifier_independent = is_independent_verifier(cand);
        chosen.verifier_score = cand.verifier_score;
        chosen.tokens = cand.tokens;
        chosen.cost = cand.cost;
        got = true;
        break;
    }

    r.budget_stopped = budget_stopped;
    r.early_stopped = false;
    r.stop_reason = stop_reason;
    r.verifier_used_count = verifier_used;
    r.non_independent_verifiers_ignored = non_independent;

    if (!got) {
        r.status = budget_stopped ? Status::NoDataBudgetExhausted
                                  : Status::NoDataNoValidAnswers;
        finalize_receipt(r);
        return r;
    }

    r.accepted = 1u;
    Cluster cl;
    cl.answer_key = chosen.answer_key;
    cl.display_answer = chosen.display;
    cl.vote_weight = chosen.weight;
    cl.share = 1.0;
    cl.raw_members = 1u;
    cl.citations = chosen.citations;
    cl.has_citations = !cl.citations.empty();
    cl.citation_agreement = 1.0;
    cl.mean_verifier_score =
        chosen.verifier_independent ? clamp01(chosen.verifier_score) : 0.0;
    cl.first_index = static_cast<uint32_t>(chosen.input_index);
    cl.tie_rank = tie_rank_for(cfg.seed, chosen.answer_key);
    r.clusters.push_back(cl);

    r.total_weight = chosen.weight;
    r.winner_weight = chosen.weight;
    r.agreement = 1.0;
    r.margin = 1.0;
    r.citation_agreement = 1.0;
    r.has_citations = cl.has_citations;
    const double citation_component = cl.has_citations ? 1.0 : 0.5;
    const double verifier_component =
        chosen.verifier_independent ? clamp01(chosen.verifier_score) : 0.5;
    r.raw_confidence = clamp01(0.60 * 1.0 + 0.20 * 1.0 +
                               0.10 * citation_component +
                               0.10 * verifier_component);
    r.confidence = calibrate_confidence(r.raw_confidence, cfg.calibration);

    if (cfg.mode == VotingMode::VerifierWeighted &&
        cfg.require_independent_verifier && verifier_used == 0u) {
        r.status = (non_independent > 0u)
                       ? Status::NoDataVerifierNotIndependent
                       : Status::NoDataVerifierAbsent;
        r.has_answer = false;
        r.raw_confidence = 0.0;
        r.confidence = 0.0;
        finalize_receipt(r);
        return r;
    }
    if (cfg.require_evidence && !cl.has_citations) {
        r.status = Status::NoDataEvidenceAbsent;
        r.has_answer = false;
        r.raw_confidence = 0.0;
        r.confidence = 0.0;
        finalize_receipt(r);
        return r;
    }
    if (cfg.min_confidence > 0.0 &&
        r.confidence + cfg.tie_epsilon < cfg.min_confidence) {
        r.status = Status::AbstainLowConfidence;
        r.has_answer = false;
        finalize_receipt(r);
        return r;
    }

    r.status = Status::Ok;
    r.has_answer = true;
    r.answer = cl.answer_key;
    r.display_answer = cl.display_answer;
    r.citations = cl.citations;
    r.confidence_calibrated = cfg.calibration.enabled;
    finalize_receipt(r);
    return r;
}

// ---------------------------------------------------------------------------
// Canonical JSON receipt + verification
// ---------------------------------------------------------------------------

std::string canonical_receipt_json(const Receipt & r) {
    std::string s;
    s.reserve(1024u + r.clusters.size() * 256u);
    s += "{\"schema\":\"cyber_llama.self_consistency.receipt.v1\"";
    s += ",\"schema_version\":";
    append_json_u64(s, r.schema_version);
    s += ",\"synthetic\":";
    append_json_bool(s, r.synthetic);
    s += ",\"execution_class\":";
    append_json_string(s, r.execution_class);
    s += ",\"control\":";
    append_json_string(s, r.control);
    s += ",\"mode\":";
    append_json_string(s, voting_mode_name(r.mode));
    s += ",\"seed\":";
    append_json_u64(s, r.seed);
    s += ",\"status\":";
    append_json_string(s, status_name(r.status));
    s += ",\"reason\":";
    append_json_string(s, r.reason);
    s += ",\"has_answer\":";
    append_json_bool(s, r.has_answer);
    s += ",\"answer\":";
    append_json_string(s, r.answer);
    s += ",\"display_answer\":";
    append_json_string(s, r.display_answer);
    s += ",\"winner_weight\":";
    append_json_double(s, r.winner_weight);
    s += ",\"total_weight\":";
    append_json_double(s, r.total_weight);
    s += ",\"agreement\":";
    append_json_double(s, r.agreement);
    s += ",\"margin\":";
    append_json_double(s, r.margin);
    s += ",\"raw_confidence\":";
    append_json_double(s, r.raw_confidence);
    s += ",\"confidence\":";
    append_json_double(s, r.confidence);
    s += ",\"confidence_calibrated\":";
    append_json_bool(s, r.confidence_calibrated);
    s += ",\"citation_agreement\":";
    append_json_double(s, r.citation_agreement);
    s += ",\"has_citations\":";
    append_json_bool(s, r.has_citations);
    s += ",\"citations\":";
    append_json_string_array(s, r.citations);
    s += ",\"considered\":";
    append_json_u64(s, r.considered);
    s += ",\"evaluated\":";
    append_json_u64(s, r.evaluated);
    s += ",\"accepted\":";
    append_json_u64(s, r.accepted);
    s += ",\"invalid\":";
    append_json_u64(s, r.invalid);
    s += ",\"duplicates_dropped\":";
    append_json_u64(s, r.duplicates_dropped);
    s += ",\"duplicates_penalized\":";
    append_json_u64(s, r.duplicates_penalized);
    s += ",\"non_independent_verifiers_ignored\":";
    append_json_u64(s, r.non_independent_verifiers_ignored);
    s += ",\"verifier_used_count\":";
    append_json_u64(s, r.verifier_used_count);
    s += ",\"budget_stopped\":";
    append_json_bool(s, r.budget_stopped);
    s += ",\"early_stopped\":";
    append_json_bool(s, r.early_stopped);
    s += ",\"stop_reason\":";
    append_json_string(s, r.stop_reason);
    s += ",\"tokens_used\":";
    append_json_u64(s, r.tokens_used);
    s += ",\"cost_used\":";
    append_json_double(s, r.cost_used);
    s += ",\"clusters\":[";
    for (size_t i = 0; i < r.clusters.size(); ++i) {
        const Cluster & c = r.clusters[i];
        if (i > 0u) s.push_back(',');
        s += "{\"answer_key\":";
        append_json_string(s, c.answer_key);
        s += ",\"display_answer\":";
        append_json_string(s, c.display_answer);
        s += ",\"vote_weight\":";
        append_json_double(s, c.vote_weight);
        s += ",\"share\":";
        append_json_double(s, c.share);
        s += ",\"raw_members\":";
        append_json_u64(s, c.raw_members);
        s += ",\"citation_agreement\":";
        append_json_double(s, c.citation_agreement);
        s += ",\"has_citations\":";
        append_json_bool(s, c.has_citations);
        s += ",\"citations\":";
        append_json_string_array(s, c.citations);
        s += ",\"mean_verifier_score\":";
        append_json_double(s, c.mean_verifier_score);
        s += ",\"first_index\":";
        append_json_u64(s, c.first_index);
        s += ",\"tie_rank\":";
        append_json_string(s, c.tie_rank);
        s.push_back('}');
    }
    s += "]";
    s += ",\"input_sha256\":";
    append_json_string(s, r.input_sha256);
    s += "}";
    return s;
}

std::string compute_receipt_sha256(const Receipt & receipt) {
    return sha256_hex(canonical_receipt_json(receipt));
}

bool verify_receipt(const Receipt & receipt, std::string * error) {
    auto fail = [&](const char * msg) {
        if (error != nullptr) *error = msg;
        return false;
    };
    if (receipt.schema_version != kSchemaVersion) {
        return fail("NODATA:invalid-receipt:schema-version");
    }
    if (!receipt.synthetic ||
        receipt.execution_class != execution_class()) {
        return fail("NODATA:invalid-receipt:scope");
    }
    if (receipt.control != "consensus" &&
        receipt.control != "single-sample-greedy") {
        return fail("NODATA:invalid-receipt:control");
    }
    if (!valid_mode(receipt.mode)) {
        return fail("NODATA:invalid-receipt:mode");
    }
    if (receipt.reason != status_token(receipt.status)) {
        return fail("NODATA:invalid-receipt:reason");
    }
    if (receipt.receipt_sha256.size() != 64u) {
        return fail("NODATA:tamper:digest-length");
    }
    const std::string expected = compute_receipt_sha256(receipt);
    if (expected != receipt.receipt_sha256) {
        return fail("NODATA:tamper:receipt-digest-mismatch");
    }
    if (receipt.input_sha256.size() != 64u) {
        return fail("NODATA:tamper:input-digest-length");
    }
    if (receipt.status == Status::Ok) {
        if (!receipt.has_answer || receipt.answer.empty() ||
            receipt.display_answer.empty() || receipt.clusters.empty()) {
            return fail("NODATA:invalid-receipt:ok-without-answer");
        }
        if (receipt.answer != receipt.clusters.front().answer_key) {
            return fail("NODATA:invalid-receipt:answer-cluster-mismatch");
        }
    } else {
        if (receipt.has_answer || !receipt.answer.empty() ||
            !receipt.display_answer.empty() || !receipt.citations.empty()) {
            return fail("NODATA:invalid-receipt:abstain-or-nodata-with-answer");
        }
    }
    if (error != nullptr) error->clear();
    return true;
}

bool verify_receipt(const Receipt & receipt, const Input & input,
                    std::string * error) {
    if (!verify_receipt(receipt, error)) return false;
    const std::string recomputed =
        compute_input_sha256(input, receipt.control);
    if (recomputed != receipt.input_sha256) {
        if (error != nullptr) *error = "NODATA:tamper:input-digest-mismatch";
        return false;
    }
    if (error != nullptr) error->clear();
    return true;
}

} // namespace self_consistency
} // namespace cyber_llama
