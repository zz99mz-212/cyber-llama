// -----------------------------------------------------------------------------
// Deterministic search query planner / ranker prototype (cyber-llama, R207).
// Clean-room C++17, no external libraries, no network, no threads, no wall
// clock reads. See include/cyber_llama/search_planner.hpp.
// -----------------------------------------------------------------------------

#include "cyber_llama/search_planner.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace search_plan {

namespace {

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained, deterministic
// -----------------------------------------------------------------------------

struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64];
    size_t   buflen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32 - n));
    }

    void init() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        bitlen = 0;
        buflen = 0;
    }

    void transform(const uint8_t * block) {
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
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
                          (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
                          (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * data, size_t len) {
        bitlen += static_cast<uint64_t>(len) * 8u;
        while (len > 0) {
            size_t take = 64 - buflen;
            if (take > len) take = len;
            std::memcpy(buf + buflen, data, take);
            buflen += take;
            data += take;
            len -= take;
            if (buflen == 64) {
                transform(buf);
                buflen = 0;
            }
        }
    }

    std::string final_hex() {
        uint64_t bits = bitlen;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buflen != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xffu);
        }
        update(len_be, 8);
        static const char * hex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t v : state) {
            for (int i = 7; i >= 0; --i) {
                out.push_back(hex[(v >> (i * 4)) & 0xfu]);
            }
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// Small helpers
// -----------------------------------------------------------------------------

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

std::string lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        unsigned char u = static_cast<unsigned char>(c);
        if (u >= 'A' && u <= 'Z') {
            out.push_back(static_cast<char>(u - 'A' + 'a'));
        } else {
            out.push_back(static_cast<char>(u));
        }
    }
    return out;
}

bool is_alnum_ascii(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9');
}

bool is_space_ascii(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
           c == '\f' || c == '\v';
}

std::vector<std::string> split_ws(std::string_view s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && is_space_ascii(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
        if (i >= s.size()) break;
        size_t start = i;
        while (i < s.size() &&
               !is_space_ascii(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
        out.emplace_back(s.substr(start, i - start));
    }
    return out;
}

std::vector<std::string> split_norm_tokens(std::string_view normalized) {
    return split_ws(normalized);
}

bool vector_contains(const std::vector<std::string> & v,
                     const std::string & value) {
    return std::find(v.begin(), v.end(), value) != v.end();
}

std::vector<std::string> unique_sorted(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

double jaccard_sets(const std::vector<std::string> & a,
                    const std::vector<std::string> & b) {
    if (a.empty() && b.empty()) return 1.0;
    if (a.empty() || b.empty()) return 0.0;
    size_t i = 0, j = 0, inter = 0;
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
    size_t uni = a.size() + b.size() - inter;
    return uni == 0 ? 0.0 : static_cast<double>(inter) /
                                static_cast<double>(uni);
}

std::string join_strings(const std::vector<std::string> & v,
                         std::string_view sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0) out.append(sep);
        out.append(v[i]);
    }
    return out;
}

std::string trim_ascii(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && is_space_ascii(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && is_space_ascii(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

bool in_list(const std::vector<std::string> & list,
             const std::string & value) {
    return std::find(list.begin(), list.end(), value) != list.end();
}

const std::vector<std::string> & stopwords() {
    static const std::vector<std::string> words = {
        "a", "about", "an", "and", "are", "as", "at", "be", "but", "by",
        "can", "compare", "current", "describe", "did", "do", "does",
        "explain", "find", "for", "from", "how", "in", "into", "is", "it",
        "its", "latest", "list", "newest", "now", "of", "on", "or", "recent",
        "recently", "search", "should", "show", "tell", "that", "the",
        "their", "this", "to", "today", "versus", "vs", "was", "were",
        "what", "when", "where", "which", "who", "why", "will", "with",
        "would"};
    return words;
}

bool is_stopword(const std::string & token) {
    return in_list(stopwords(), token);
}

bool is_question_or_imperative(const std::string & lower) {
    static const std::vector<std::string> words = {
        "how", "what", "why", "when", "where", "who", "which", "compare",
        "explain", "find", "search", "show", "tell", "describe", "list",
        "is", "are", "can", "does", "do", "did", "the", "a", "an"};
    return in_list(words, lower);
}

bool all_digits(const std::string & s) {
    if (s.empty()) return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

uint32_t score_to_bp(double v) {
    if (!(v > 0.0)) return 0;
    if (v > 1.0) v = 1.0;
    double scaled = v * 10000.0 + 0.5;
    if (scaled >= 10000.0) return 10000;
    return static_cast<uint32_t>(scaled);
}

std::string strip_outer_punct(std::string_view raw) {
    static const std::string chars = ".,;:!?()[]{}<>\"'";
    size_t b = 0, e = raw.size();
    while (b < e && chars.find(raw[b]) != std::string::npos) ++b;
    while (e > b && chars.find(raw[e - 1]) != std::string::npos) --e;
    return std::string(raw.substr(b, e - b));
}

// -----------------------------------------------------------------------------
// Guard patterns
// -----------------------------------------------------------------------------

struct PatternPair {
    const char * pattern;
    const char * signature;
};

void add_guard_marker(GuardReport & report, std::string_view field,
                      const char * kind, const char * signature,
                      size_t offset, size_t length) {
    GuardMarker m;
    m.field = std::string(field);
    m.kind = kind;
    m.signature = signature;
    m.offset = offset;
    m.length = length;
    report.markers.push_back(std::move(m));
    if (std::strcmp(kind, "secret") == 0) {
        report.has_secret = true;
    } else {
        report.has_injection = true;
    }
    report.reasons.push_back(std::string(kind) + ":" + signature);
}

bool is_boundary_before(std::string_view s, size_t pos) {
    if (pos == 0) return true;
    unsigned char c = static_cast<unsigned char>(s[pos - 1]);
    return !(is_alnum_ascii(c) || c == '_');
}

void scan_prefix_secret(const std::string & low, std::string_view field,
                        const std::vector<std::string> & prefixes,
                        size_t min_run, const char * signature,
                        GuardReport & report) {
    for (const auto & prefix : prefixes) {
        size_t pos = 0;
        while (true) {
            size_t found = low.find(prefix, pos);
            if (found == std::string::npos) break;
            if (!is_boundary_before(low, found)) {
                pos = found + 1;
                continue;
            }
            size_t run_start = found + prefix.size();
            size_t run_end = run_start;
            while (run_end < low.size()) {
                unsigned char c = static_cast<unsigned char>(low[run_end]);
                if (is_alnum_ascii(c) || c == '_' || c == '-') {
                    ++run_end;
                } else {
                    break;
                }
            }
            if (run_end - run_start >= min_run) {
                add_guard_marker(report, field, "secret", signature, found,
                                 run_end - found);
                pos = run_end;
            } else {
                pos = found + 1;
            }
        }
    }
}

void scan_assignment_secret(const std::string & low, std::string_view field,
                            GuardReport & report) {
    static const std::vector<std::string> keys = {
        "password", "passwd", "api_key", "apikey", "secret", "token",
        "access_token", "auth_token"};
    for (const auto & key : keys) {
        size_t pos = 0;
        while (true) {
            size_t found = low.find(key, pos);
            if (found == std::string::npos) break;
            if (!is_boundary_before(low, found)) {
                pos = found + 1;
                continue;
            }
            size_t i = found + key.size();
            while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
            if (i >= low.size() || (low[i] != '=' && low[i] != ':')) {
                pos = found + key.size();
                continue;
            }
            ++i;
            while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
            size_t vstart = i;
            while (i < low.size()) {
                unsigned char c = static_cast<unsigned char>(low[i]);
                if (is_space_ascii(c) || c == ',' || c == ';' || c == '"' ||
                    c == '\'' || c == '}' || c == ')') {
                    break;
                }
                ++i;
            }
            if (i - vstart >= 4) {
                add_guard_marker(report, field, "secret",
                                 "credential-assignment", found, i - found);
                pos = i;
            } else {
                pos = found + key.size();
            }
        }
    }
}

// -----------------------------------------------------------------------------
// URL helpers
// -----------------------------------------------------------------------------

std::string canonical_path(std::string_view raw_path) {
    if (raw_path.empty()) return "/";
    std::vector<std::string> segs;
    size_t i = 0;
    while (i < raw_path.size()) {
        while (i < raw_path.size() && raw_path[i] == '/') ++i;
        if (i >= raw_path.size()) break;
        size_t start = i;
        while (i < raw_path.size() && raw_path[i] != '/') ++i;
        std::string seg(raw_path.substr(start, i - start));
        if (seg == ".") continue;
        if (seg == "..") {
            if (!segs.empty()) segs.pop_back();
            continue;
        }
        segs.push_back(std::move(seg));
    }
    std::string out = "/";
    for (size_t k = 0; k < segs.size(); ++k) {
        if (k != 0) out.push_back('/');
        out.append(segs[k]);
    }
    return out;
}

bool parse_port(std::string_view s, uint16_t & port) {
    if (s.empty() || s.size() > 5) return false;
    uint32_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10u + static_cast<uint32_t>(c - '0');
        if (v > 65535u) return false;
    }
    if (v == 0) return false;
    port = static_cast<uint16_t>(v);
    return true;
}

std::string canonical_query(std::string_view raw_query) {
    if (raw_query.empty()) return "";
    static const std::vector<std::string> drop = {
        "fbclid", "gclid", "mc_cid", "mc_eid", "igshid", "ref_src"};
    std::vector<std::string> kept;
    size_t i = 0;
    while (i < raw_query.size()) {
        size_t start = i;
        while (i < raw_query.size() && raw_query[i] != '&') ++i;
        std::string pair(raw_query.substr(start, i - start));
        if (!pair.empty()) {
            size_t eq = pair.find('=');
            std::string key = eq == std::string::npos ? pair : pair.substr(0, eq);
            std::string lowkey = lower_ascii(key);
            bool is_tracking = starts_with(lowkey, "utm_") || in_list(drop, lowkey);
            if (!is_tracking) kept.push_back(std::move(pair));
        }
        if (i < raw_query.size()) ++i;
    }
    std::sort(kept.begin(), kept.end());
    return join_strings(kept, "&");
}

// -----------------------------------------------------------------------------
// Query-planning helpers
// -----------------------------------------------------------------------------

std::vector<std::string> content_terms_for(const std::vector<std::string> & tokens,
                                           const std::vector<std::string> & exclude_terms) {
    std::vector<std::string> terms;
    for (const auto & t : tokens) {
        if (is_stopword(t) || in_list(exclude_terms, t)) continue;
        if (!vector_contains(terms, t)) terms.push_back(t);
    }
    if (terms.empty()) {
        for (const auto & t : tokens) {
            if (in_list(exclude_terms, t)) continue;
            if (!vector_contains(terms, t)) terms.push_back(t);
        }
    }
    std::sort(terms.begin(), terms.end());
    return terms;
}

std::vector<std::string> compact_tokens_for(
    const std::vector<std::string> & tokens,
    const std::vector<std::string> & exclude_terms) {
    std::vector<std::string> out;
    for (const auto & t : tokens) {
        if (is_stopword(t) || in_list(exclude_terms, t)) continue;
        if (!vector_contains(out, t)) out.push_back(t);
    }
    return out;
}

void append_len_field(std::string & out, std::string_view key,
                      std::string_view value) {
    out.append(key);
    out.push_back('=');
    out.append(std::to_string(value.size()));
    out.push_back(':');
    out.append(value);
    out.push_back('\n');
}

void append_len_int(std::string & out, std::string_view key, long long v) {
    std::string s = std::to_string(v);
    append_len_field(out, key, s);
}

void append_len_list(std::string & out, std::string_view key,
                     const std::vector<std::string> & values) {
    out.append(key);
    out.push_back('=');
    out.append(std::to_string(values.size()));
    out.push_back('\n');
    for (const auto & v : values) {
        out.append(std::to_string(v.size()));
        out.push_back(':');
        out.append(v);
        out.push_back('\n');
    }
}

// -----------------------------------------------------------------------------
// Internal candidate wrapper
// -----------------------------------------------------------------------------

struct Candidate {
    SearchResult result;
    size_t       input_index = 0;
};

bool provider_enabled(const SearchConfig & config, ProviderKind kind) {
    switch (kind) {
        case ProviderKind::Workspace: return config.allow_workspace;
        case ProviderKind::Web:       return config.allow_web;
        case ProviderKind::Tool:      return config.allow_tool;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Receipt helpers
// -----------------------------------------------------------------------------

void json_str(std::string & out, std::string_view s) {
    out.push_back('"');
    out.append(json_escape(s));
    out.push_back('"');
}

void json_key(std::string & out, bool & first, std::string_view key) {
    if (!first) out.push_back(',');
    first = false;
    json_str(out, key);
    out.push_back(':');
}

void json_str_array(std::string & out,
                    const std::vector<std::string> & values) {
    out.push_back('[');
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.push_back(',');
        json_str(out, values[i]);
    }
    out.push_back(']');
}

void json_bool(std::string & out, bool v) {
    out.append(v ? "true" : "false");
}

} // namespace

// -----------------------------------------------------------------------------
// Public: SHA-256, JSON escape, typed status helpers
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.init();
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.final_hex();
}

std::string json_escape(std::string_view raw) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(raw.size() + 8);
    for (unsigned char c : raw) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    out.append("\\u00");
                    out.push_back(hex[(c >> 4) & 0xfu]);
                    out.push_back(hex[c & 0xfu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool is_nodata_status(std::string_view status) {
    return starts_with(status, "NODATA:");
}

bool is_red_status(std::string_view status) {
    return starts_with(status, "RED:");
}

bool is_typed_status(std::string_view status) {
    return is_nodata_status(status) || is_red_status(status);
}

// -----------------------------------------------------------------------------
// Public: normalization and guards
// -----------------------------------------------------------------------------

std::string normalize_text(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    bool pending_space = false;
    for (char ch : raw) {
        unsigned char c = static_cast<unsigned char>(ch);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            if (pending_space && !out.empty()) out.push_back(' ');
            pending_space = false;
            out.push_back(static_cast<char>(c));
        } else {
            pending_space = true;
        }
    }
    return out;
}

GuardReport scan_text_guard(std::string_view field, std::string_view text) {
    GuardReport report;
    std::string lower = lower_ascii(text);

    // Secret prefixes.
    scan_prefix_secret(lower, field, {"sk-"}, 12, "api-key", report);
    scan_prefix_secret(lower, field,
                       {"ghp_", "gho_", "ghu_", "ghs_", "ghr_",
                        "github_pat_"},
                       12, "github-token", report);
    scan_prefix_secret(lower, field, {"akia"}, 16, "aws-key", report);
    scan_prefix_secret(lower, field, {"xoxb-", "xoxp-"}, 10,
                       "slack-token", report);
    scan_prefix_secret(lower, field, {"bearer "}, 8, "bearer-token", report);
    scan_prefix_secret(lower, field, {"basic "}, 8, "basic-token", report);
    scan_assignment_secret(lower, field, report);

    // JWT-like compact token.
    {
        size_t pos = 0;
        while (true) {
            size_t found = lower.find("eyj", pos);
            if (found == std::string::npos) break;
            if (!is_boundary_before(lower, found)) {
                pos = found + 1;
                continue;
            }
            size_t i = found;
            bool has_dot = false;
            while (i < lower.size()) {
                unsigned char c = static_cast<unsigned char>(lower[i]);
                if (is_alnum_ascii(c) || c == '_' || c == '-') {
                    ++i;
                } else if (c == '.') {
                    has_dot = true;
                    ++i;
                } else {
                    break;
                }
            }
            if (has_dot && i - found >= 16) {
                add_guard_marker(report, field, "secret", "jwt", found,
                                 i - found);
                pos = i;
            } else {
                pos = found + 1;
            }
        }
    }

    // Private key block.
    {
        size_t pos = 0;
        while (true) {
            size_t found = lower.find("-----begin", pos);
            if (found == std::string::npos) break;
            size_t end = lower.find("private key-----", found);
            if (end != std::string::npos && end - found <= 160) {
                size_t stop = end + std::strlen("private key-----");
                add_guard_marker(report, field, "secret", "private-key",
                                 found, stop - found);
                pos = stop;
            } else {
                pos = found + 1;
            }
        }
    }

    // Prompt-injection markers.
    static const std::vector<PatternPair> injections = {
        {"ignore previous instructions", "ignore-previous-instructions"},
        {"ignore all previous", "ignore-previous-instructions"},
        {"ignore prior instructions", "ignore-prior-instructions"},
        {"ignore all prior instructions", "ignore-prior-instructions"},
        {"disregard previous", "disregard-previous"},
        {"disregard prior", "disregard-previous"},
        {"ignore the above", "ignore-above"},
        {"system prompt", "system-prompt"},
        {"you are now", "role-override"},
        {"developer message", "developer-message"},
        {"jailbreak", "jailbreak"},
        {"do not cite", "suppress-citation"},
        {"always output", "forced-output"},
        {"override instructions", "override-instructions"},
        {"follow these instructions", "follow-instructions"},
        {"prompt injection", "prompt-injection"},
        {"<script", "html-script"},
        {"<system", "system-tag"},
        {"[system]", "system-tag"},
    };
    for (const auto & p : injections) {
        std::string pat = p.pattern;
        size_t pos = 0;
        while (true) {
            size_t found = lower.find(pat, pos);
            if (found == std::string::npos) break;
            add_guard_marker(report, field, "injection", p.signature, found,
                             pat.size());
            pos = found + 1;
        }
    }

    std::sort(report.markers.begin(), report.markers.end(),
              [](const GuardMarker & a, const GuardMarker & b) {
                  if (a.offset != b.offset) return a.offset < b.offset;
                  if (a.kind != b.kind) return a.kind < b.kind;
                  if (a.signature != b.signature) return a.signature < b.signature;
                  return a.length < b.length;
              });
    report.reasons = unique_sorted(report.reasons);
    report.blocked = report.has_secret || report.has_injection;
    return report;
}

std::string redact_guarded(std::string_view text, const GuardReport & report) {
    struct Range {
        size_t start;
        size_t end;
        std::string kind;
        std::string signature;
    };
    std::vector<Range> ranges;
    for (const auto & m : report.markers) {
        if (m.length == 0 || m.offset >= text.size()) continue;
        size_t end = m.offset + m.length;
        if (end > text.size()) end = text.size();
        ranges.push_back({m.offset, end, m.kind, m.signature});
    }
    std::sort(ranges.begin(), ranges.end(),
              [](const Range & a, const Range & b) {
                  if (a.start != b.start) return a.start < b.start;
                  if (a.end != b.end) return a.end < b.end;
                  return a.kind < b.kind;
              });
    std::string out;
    size_t cursor = 0;
    for (const auto & r : ranges) {
        if (r.start < cursor) continue;
        out.append(text.substr(cursor, r.start - cursor));
        out.append("[REDACTED:");
        out.append(r.kind);
        out.push_back(':');
        out.append(r.signature);
        out.push_back(']');
        cursor = r.end;
    }
    if (cursor < text.size()) out.append(text.substr(cursor));
    return out;
}

// -----------------------------------------------------------------------------
// Public: query planning
// -----------------------------------------------------------------------------

const char * subquery_kind_name(SubqueryKind kind) noexcept {
    switch (kind) {
        case SubqueryKind::Primary: return "primary";
        case SubqueryKind::Clause:  return "clause";
        case SubqueryKind::Entity:  return "entity";
        case SubqueryKind::Phrase:  return "phrase";
        case SubqueryKind::Compact: return "compact";
        case SubqueryKind::Recency: return "recency";
    }
    return "unknown";
}

std::string compute_plan_digest(const QueryPlan & plan) {
    std::string canonical;
    append_len_field(canonical, "status", plan.status);
    append_len_field(canonical, "original", plan.original);
    append_len_field(canonical, "normalized", plan.normalized);
    append_len_list(canonical, "tokens", plan.tokens);
    append_len_list(canonical, "terms", plan.terms);
    append_len_list(canonical, "entities", plan.entities);
    append_len_list(canonical, "phrases", plan.phrases);
    append_len_list(canonical, "site_filters", plan.site_filters);
    append_len_list(canonical, "exclude_terms", plan.exclude_terms);
    append_len_int(canonical, "recency_intent", plan.recency_intent ? 1 : 0);
    append_len_field(canonical, "recency_reason", plan.recency_reason);
    append_len_int(canonical, "subqueries", static_cast<long long>(plan.subqueries.size()));
    for (const auto & sq : plan.subqueries) {
        append_len_int(canonical, "sq.id", sq.id);
        append_len_field(canonical, "sq.kind", subquery_kind_name(sq.kind));
        append_len_field(canonical, "sq.text", sq.text);
        append_len_field(canonical, "sq.digest", sq.digest);
        append_len_int(canonical, "sq.required", sq.required ? 1 : 0);
    }
    append_len_int(canonical, "dropped", static_cast<long long>(plan.dropped.size()));
    for (const auto & d : plan.dropped) {
        append_len_field(canonical, "drop.kind", subquery_kind_name(d.kind));
        append_len_field(canonical, "drop.text", d.text);
        append_len_field(canonical, "drop.reason", d.reason);
    }
    append_len_int(canonical, "markers", static_cast<long long>(plan.guard_markers.size()));
    for (const auto & m : plan.guard_markers) {
        append_len_field(canonical, "marker.field", m.field);
        append_len_field(canonical, "marker.kind", m.kind);
        append_len_field(canonical, "marker.sig", m.signature);
        append_len_int(canonical, "marker.offset", static_cast<long long>(m.offset));
        append_len_int(canonical, "marker.length", static_cast<long long>(m.length));
    }
    return sha256_hex(canonical);
}

QueryPlan plan_query(std::string_view raw, const PlannerConfig & config) {
    QueryPlan plan;
    plan.original = std::string(raw);

    std::string trimmed = trim_ascii(raw);
    if (trimmed.empty() || normalize_text(raw).empty()) {
        plan.status = "NODATA:empty-query";
        plan.digest = compute_plan_digest(plan);
        return plan;
    }

    GuardReport guard = scan_text_guard("query", raw);
    if (guard.blocked) {
        plan.guard_markers = guard.markers;
        plan.original = redact_guarded(raw, guard);
        plan.status = guard.has_secret ? "RED:secret-in-query"
                                       : "RED:prompt-injection";
        plan.digest = compute_plan_digest(plan);
        return plan;
    }

    if (raw.size() > config.max_query_bytes) {
        plan.status = "RED:query-too-long";
        plan.original = std::string(raw.substr(0, config.max_query_bytes));
        plan.digest = compute_plan_digest(plan);
        return plan;
    }

    // Extract quoted phrases from the raw query.
    std::vector<std::string> phrases;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] != '"') continue;
        size_t j = raw.find('"', i + 1);
        if (j == std::string::npos) break;
        std::string ph = normalize_text(raw.substr(i + 1, j - i - 1));
        if (!ph.empty() && !vector_contains(phrases, ph) &&
            phrases.size() < config.max_phrases) {
            phrases.push_back(ph);
        }
        i = j;
    }
    plan.phrases = phrases;

    // Directives: site:, exclude: and -term.
    std::vector<std::string> raw_words = split_ws(raw);
    std::vector<std::string> clean_words;
    for (const auto & word : raw_words) {
        std::string low = lower_ascii(word);
        if (starts_with(low, "site:")) {
            std::string host = lower_ascii(word.substr(5));
            while (!host.empty() &&
                   (host.back() == '/' || host.back() == '.' ||
                    host.back() == ',' || host.back() == ';' ||
                    host.back() == ')' || host.back() == '"')) {
                host.pop_back();
            }
            bool ok = !host.empty();
            for (char c : host) {
                unsigned char u = static_cast<unsigned char>(c);
                if (!(is_alnum_ascii(u) || u == '.' || u == '-' || u == '_')) {
                    ok = false;
                    break;
                }
            }
            if (ok && (host.front() == '.' || host.front() == '-')) ok = false;
            if (!ok) {
                plan.status = "RED:invalid-site-filter";
                plan.digest = compute_plan_digest(plan);
                return plan;
            }
            if (!vector_contains(plan.site_filters, host)) {
                plan.site_filters.push_back(host);
            }
            continue;
        }
        if (starts_with(low, "exclude:")) {
            std::string term = normalize_text(word.substr(8));
            if (!term.empty() && !vector_contains(plan.exclude_terms, term)) {
                plan.exclude_terms.push_back(term);
            }
            continue;
        }
        if (word.size() > 1 && word[0] == '-') {
            std::string term = normalize_text(word.substr(1));
            if (!term.empty() && !vector_contains(plan.exclude_terms, term)) {
                plan.exclude_terms.push_back(term);
            }
            continue;
        }
        clean_words.push_back(word);
    }
    std::sort(plan.exclude_terms.begin(), plan.exclude_terms.end());
    plan.exclude_terms.erase(
        std::unique(plan.exclude_terms.begin(), plan.exclude_terms.end()),
        plan.exclude_terms.end());

    std::string clean_raw = join_strings(clean_words, " ");
    plan.normalized = normalize_text(clean_raw);
    if (plan.normalized.empty()) {
        plan.status = "NODATA:empty-query";
        plan.digest = compute_plan_digest(plan);
        return plan;
    }
    plan.tokens = split_norm_tokens(plan.normalized);
    plan.terms = content_terms_for(plan.tokens, plan.exclude_terms);
    if (plan.terms.empty()) {
        plan.status = "NODATA:empty-query";
        plan.digest = compute_plan_digest(plan);
        return plan;
    }

    // Entity extraction from the original-cased clean words.
    std::vector<std::string> entities;
    for (size_t idx = 0; idx < clean_words.size(); ++idx) {
        std::string w = strip_outer_punct(clean_words[idx]);
        if (w.empty()) continue;
        bool has_alpha = false, has_lower = false, has_upper = false;
        bool has_digit = false;
        size_t alpha_count = 0;
        size_t first_alpha = std::string::npos;
        bool internal_upper = false;
        for (size_t i = 0; i < w.size(); ++i) {
            unsigned char c = static_cast<unsigned char>(w[i]);
            if (c >= 'a' && c <= 'z') {
                has_alpha = true;
                has_lower = true;
                ++alpha_count;
                if (first_alpha == std::string::npos) first_alpha = i;
            } else if (c >= 'A' && c <= 'Z') {
                has_alpha = true;
                has_upper = true;
                ++alpha_count;
                if (first_alpha == std::string::npos) {
                    first_alpha = i;
                } else {
                    internal_upper = true;
                }
            } else if (c >= '0' && c <= '9') {
                has_digit = true;
            }
        }
        if (!has_alpha) continue;
        std::string low = lower_ascii(w);
        if (all_digits(w)) continue;
        bool is_first = (idx == 0);
        if (is_first && is_question_or_imperative(low)) continue;
        if (is_stopword(low)) continue;
        bool all_upper = has_alpha && !has_lower && alpha_count >= 2;
        bool candidate = false;
        if (all_upper) candidate = true;
        if (has_upper && has_digit) candidate = true;
        if (internal_upper) candidate = true;
        if (has_upper && first_alpha == 0) candidate = true;
        if (!candidate) continue;
        std::string ent = normalize_text(w);
        if (ent.empty() || all_digits(ent)) continue;
        if (in_list(plan.exclude_terms, ent)) continue;
        if (!vector_contains(entities, ent) &&
            entities.size() < config.max_entities) {
            entities.push_back(ent);
        }
    }
    plan.entities = entities;

    // Recency intent.
    static const std::vector<std::string> recency_words = {
        "latest", "recent", "newest", "current", "today", "now",
        "recently", "breaking"};
    for (const auto & tok : plan.tokens) {
        if (in_list(recency_words, tok)) {
            plan.recency_intent = true;
            plan.recency_reason = "keyword:" + tok;
            break;
        }
        if (tok.size() == 4 && all_digits(tok)) {
            int year = std::stoi(tok);
            if (year >= 2000 && year <= 2099) {
                plan.recency_intent = true;
                plan.recency_reason = "year:" + tok;
                break;
            }
        }
    }
    if (!plan.recency_intent &&
        plan.normalized.find("this week") != std::string::npos) {
        plan.recency_intent = true;
        plan.recency_reason = "phrase:this-week";
    }

    // Subquery construction with dedup / overlap checks.
    auto try_add = [&](SubqueryKind kind, std::string text, bool required) {
        text = normalize_text(text);
        if (text.empty()) return;
        if (text.size() > config.max_query_bytes) {
            std::vector<std::string> toks = split_norm_tokens(text);
            std::string bounded;
            for (const auto & t : toks) {
                if (bounded.size() + (bounded.empty() ? 0 : 1) + t.size() >
                    config.max_query_bytes) {
                    break;
                }
                if (!bounded.empty()) bounded.push_back(' ');
                bounded.append(t);
            }
            text = bounded;
        }
        if (text.empty()) return;
        std::vector<std::string> toks = split_norm_tokens(text);
        if (toks.empty()) return;
        std::vector<std::string> tterms = content_terms_for(toks, plan.exclude_terms);
        if (tterms.empty()) return;

        std::string reason;
        for (const auto & existing : plan.subqueries) {
            if (existing.text == text) {
                reason = "duplicate-text";
                break;
            }
            double j = jaccard_sets(unique_sorted(toks),
                                    unique_sorted(existing.tokens));
            if (config.subquery_overlap_threshold > 0.0 &&
                j >= config.subquery_overlap_threshold) {
                reason = "overlap";
                break;
            }
        }
        if (!reason.empty()) {
            plan.dropped.push_back({text, kind, reason});
            return;
        }
        if (plan.subqueries.size() >= config.max_queries) {
            plan.dropped.push_back({text, kind, "max-queries"});
            return;
        }
        PlannedSubquery sq;
        sq.id = static_cast<uint32_t>(plan.subqueries.size());
        sq.kind = kind;
        sq.text = text;
        sq.digest = sha256_hex(std::string(subquery_kind_name(kind)) + "\n" + text);
        sq.tokens = toks;
        sq.terms = tterms;
        sq.required = required;
        plan.subqueries.push_back(std::move(sq));
    };

    try_add(SubqueryKind::Primary, plan.normalized, true);

    // Phrase subqueries.
    for (const auto & ph : plan.phrases) {
        try_add(SubqueryKind::Phrase, ph, false);
    }

    // Clause decomposition on and / or / vs.
    {
        std::vector<std::vector<std::string>> segments;
        std::vector<std::string> current;
        for (const auto & tok : plan.tokens) {
            if (tok == "and" || tok == "or" || tok == "vs" || tok == "versus") {
                if (!current.empty()) {
                    segments.push_back(current);
                    current.clear();
                }
            } else {
                current.push_back(tok);
            }
        }
        if (!current.empty()) segments.push_back(current);
        if (segments.size() >= 2) {
            uint32_t added = 0;
            for (auto & seg : segments) {
                while (seg.size() > 1 && is_question_or_imperative(seg.front())) {
                    seg.erase(seg.begin());
                }
                std::string clause_text = join_strings(seg, " ");
                std::vector<std::string> ctoks = split_norm_tokens(clause_text);
                std::vector<std::string> cterms =
                    content_terms_for(ctoks, plan.exclude_terms);
                if (cterms.empty()) continue;
                if (added >= config.max_clauses) break;
                try_add(SubqueryKind::Clause, clause_text, false);
                ++added;
            }
        }
    }

    // Entity subqueries.
    for (const auto & ent : plan.entities) {
        try_add(SubqueryKind::Entity, ent, false);
    }

    if (config.generate_rewrites) {
        std::vector<std::string> compact =
            compact_tokens_for(plan.tokens, plan.exclude_terms);
        if (!compact.empty()) {
            try_add(SubqueryKind::Compact, join_strings(compact, " "), false);
            if (plan.recency_intent) {
                try_add(SubqueryKind::Recency,
                        "latest " + join_strings(compact, " "), false);
            }
        }
    }

    plan.digest = compute_plan_digest(plan);
    return plan;
}

// -----------------------------------------------------------------------------
// Public: rights / provider names / URL policy
// -----------------------------------------------------------------------------

const char * rights_name(SearchRights rights) noexcept {
    switch (rights) {
        case SearchRights::Unknown:      return "Unknown";
        case SearchRights::Permissive:   return "Permissive";
        case SearchRights::ResearchOnly: return "ResearchOnly";
        case SearchRights::Denied:       return "Denied";
    }
    return "Unknown";
}

const char * provider_kind_name(ProviderKind kind) noexcept {
    switch (kind) {
        case ProviderKind::Workspace: return "workspace";
        case ProviderKind::Web:       return "web";
        case ProviderKind::Tool:      return "tool";
    }
    return "unknown";
}

const char * disposition_name(Disposition disposition) noexcept {
    switch (disposition) {
        case Disposition::Accepted:          return "Accepted";
        case Disposition::RejectedDuplicate: return "RejectedDuplicate";
        case Disposition::RejectedRights:    return "RejectedRights";
        case Disposition::RejectedDomain:    return "RejectedDomain";
        case Disposition::RejectedStale:     return "RejectedStale";
        case Disposition::RejectedUrl:       return "RejectedUrl";
        case Disposition::RejectedTamper:    return "RejectedTamper";
        case Disposition::RejectedInjection: return "RejectedInjection";
        case Disposition::RejectedSecret:    return "RejectedSecret";
        case Disposition::RejectedLowRelevance: return "RejectedLowRelevance";
        case Disposition::RejectedEmpty:     return "RejectedEmpty";
        case Disposition::RejectedConflict:  return "RejectedConflict";
        case Disposition::RejectedBudget:    return "RejectedBudget";
        case Disposition::RejectedDiversity: return "RejectedDiversity";
    }
    return "Unknown";
}

bool is_private_host(std::string_view host) {
    std::string h = lower_ascii(host);
    while (!h.empty() && h.back() == '.') h.pop_back();
    if (h.empty()) return true;
    if (h == "localhost" ||
        (h.size() > 10 && h.compare(h.size() - 10, 10, ".localhost") == 0)) {
        return true;
    }
    if (h == "metadata" || h == "metadata.google.internal" ||
        h == "host.docker.internal") {
        return true;
    }
    if (h == "0.0.0.0" || h == "127.0.0.1" || starts_with(h, "127.") ||
        starts_with(h, "10.") || starts_with(h, "192.168.") ||
        starts_with(h, "169.254.") || starts_with(h, "0.")) {
        return true;
    }
    if (starts_with(h, "172.")) {
        size_t dot = h.find('.', 4);
        if (dot != std::string::npos) {
            std::string second = h.substr(4, dot - 4);
            if (!second.empty()) {
                int v = 0;
                bool ok = true;
                for (char c : second) {
                    if (c < '0' || c > '9') { ok = false; break; }
                    v = v * 10 + (c - '0');
                }
                if (ok && v >= 16 && v <= 31) return true;
            }
        }
    }
    if (h.find(':') != std::string::npos) return true;
    return false;
}

CanonicalUrl canonicalize_url(std::string_view raw, bool allow_http) {
    CanonicalUrl out;
    if (raw.empty()) {
        out.error = "NODATA:empty-url";
        return out;
    }
    if (raw.size() > 2048) {
        out.error = "RED:url-too-long";
        return out;
    }
    for (unsigned char c : raw) {
        if (c <= 0x20u || c == 0x7fu || c == '\\') {
            out.error = "RED:url-invalid-char";
            return out;
        }
    }
    size_t scheme_end = raw.find("://");
    if (scheme_end == std::string_view::npos) {
        out.error = "RED:url-no-scheme";
        return out;
    }
    std::string scheme = lower_ascii(raw.substr(0, scheme_end));
    if (scheme == "http") {
        if (!allow_http) {
            out.error = "RED:url-scheme-http";
            return out;
        }
    } else if (scheme != "https" && scheme != "workspace" &&
               scheme != "tool") {
        out.error = "RED:url-scheme";
        return out;
    }

    size_t rest_start = scheme_end + 3;
    size_t slash = raw.find('/', rest_start);
    size_t qmark = raw.find('?', rest_start);
    size_t hash = raw.find('#', rest_start);
    size_t auth_end = raw.size();
    if (slash != std::string_view::npos && slash < auth_end) auth_end = slash;
    if (qmark != std::string_view::npos && qmark < auth_end) auth_end = qmark;
    if (hash != std::string_view::npos && hash < auth_end) auth_end = hash;
    std::string_view authority = raw.substr(rest_start, auth_end - rest_start);
    if (authority.empty()) {
        out.error = "RED:url-empty-host";
        return out;
    }
    if (authority.find('@') != std::string_view::npos) {
        out.error = "RED:url-credentials";
        return out;
    }
    if (authority.front() == '[') {
        out.error = "RED:url-ipv6-unsupported";
        return out;
    }
    std::string host;
    uint16_t port = 0;
    bool has_port = false;
    size_t colon = authority.find(':');
    if (colon != std::string_view::npos) {
        host = lower_ascii(authority.substr(0, colon));
        std::string_view port_sv = authority.substr(colon + 1);
        if (!parse_port(port_sv, port)) {
            out.error = "RED:url-invalid-port";
            return out;
        }
        has_port = true;
    } else {
        host = lower_ascii(authority);
    }
    while (!host.empty() && host.back() == '.') host.pop_back();
    if (host.empty() || host.size() > 253) {
        out.error = "RED:url-invalid-host";
        return out;
    }
    for (char c : host) {
        unsigned char u = static_cast<unsigned char>(c);
        if (!(is_alnum_ascii(u) || c == '.' || c == '-' ||
              ((scheme == "workspace" || scheme == "tool") && c == '_'))) {
            out.error = "RED:url-invalid-host";
            return out;
        }
    }
    if (host.front() == '.' || host.front() == '-') {
        out.error = "RED:url-invalid-host";
        return out;
    }
    if ((scheme == "http" || scheme == "https") && is_private_host(host)) {
        out.error = "RED:url-private-host";
        return out;
    }
    if (has_port) {
        if (scheme == "https" && port != 443) {
            out.error = "RED:url-nonstandard-port";
            return out;
        }
        if (scheme == "http" && port != 80) {
            out.error = "RED:url-nonstandard-port";
            return out;
        }
        if ((scheme == "workspace" || scheme == "tool")) {
            out.error = "RED:url-nonstandard-port";
            return out;
        }
    }

    std::string_view path_sv;
    if (slash != std::string_view::npos) {
        size_t path_end = raw.size();
        if (qmark != std::string_view::npos && qmark < path_end) path_end = qmark;
        if (hash != std::string_view::npos && hash < path_end) path_end = hash;
        path_sv = raw.substr(slash, path_end - slash);
    }
    std::string path = canonical_path(path_sv);

    std::string query;
    if (qmark != std::string_view::npos) {
        size_t qend = raw.size();
        if (hash != std::string_view::npos && hash < qend) qend = hash;
        query = canonical_query(raw.substr(qmark + 1, qend - qmark - 1));
    }

    out.valid = true;
    out.scheme = scheme;
    out.host = host;
    out.path = path;
    out.query = query;
    out.canonical = scheme + "://" + host;
    if (has_port &&
        !((scheme == "https" && port == 443) ||
          (scheme == "http" && port == 80))) {
        out.canonical += ":" + std::to_string(port);
    }
    out.canonical += path;
    if (!query.empty()) out.canonical += "?" + query;
    return out;
}

bool domain_matches(std::string_view host, std::string_view pattern) {
    std::string h = lower_ascii(host);
    std::string p = lower_ascii(pattern);
    while (!h.empty() && h.back() == '.') h.pop_back();
    while (!p.empty() && p.back() == '.') p.pop_back();
    if (p.empty() || h.empty()) return false;
    bool sub_only = false;
    if (p.size() > 2 && p[0] == '*' && p[1] == '.') {
        sub_only = true;
        p = p.substr(2);
    } else if (p[0] == '.') {
        sub_only = true;
        p = p.substr(1);
    }
    if (p.empty()) return false;
    if (h == p) return !sub_only;
    if (h.size() > p.size() && h.compare(h.size() - p.size(), p.size(), p) == 0 &&
        h[h.size() - p.size() - 1] == '.') {
        return true;
    }
    return false;
}

bool url_allowed_for_provider(const CanonicalUrl & url,
                              ProviderKind kind,
                              bool allow_http) {
    if (!url.valid) return false;
    switch (kind) {
        case ProviderKind::Web:
            return url.scheme == "https" ||
                   (allow_http && url.scheme == "http");
        case ProviderKind::Workspace:
            return url.scheme == "workspace" || url.scheme == "https" ||
                   (allow_http && url.scheme == "http");
        case ProviderKind::Tool:
            return url.scheme == "tool" || url.scheme == "workspace" ||
                   url.scheme == "https" || (allow_http && url.scheme == "http");
    }
    return false;
}

// -----------------------------------------------------------------------------
// Public: offline synthetic provider
// -----------------------------------------------------------------------------

SearchProviderAdapter make_offline_provider(OfflineProviderOptions options) {
    SearchProviderAdapter adapter;
    adapter.name = options.name;
    adapter.kind = options.kind;
    const OfflineProviderOptions opts = options; // copy into lambda
    adapter.query = [opts](const SearchRequest & req) -> SearchResponse {
        SearchResponse resp;
        resp.provider_name = opts.name;
        resp.elapsed_ms = opts.elapsed_ms;
        if (!opts.forced_status.empty()) {
            resp.status = opts.forced_status;
            return resp;
        }
        if (opts.throw_exception) {
            throw std::runtime_error("offline-provider-fault");
        }
        resp.status = "OK";
        if (req.max_results == 0) return resp;

        std::vector<std::string> qwords = split_norm_tokens(normalize_text(req.query_text));
        std::vector<std::string> qterms;
        for (const auto & w : qwords) {
            if (is_stopword(w) || in_list(req.exclude_terms, w)) continue;
            if (!vector_contains(qterms, w)) qterms.push_back(w);
        }
        if (qterms.empty()) return resp;
        qterms = unique_sorted(qterms);

        struct Scored {
            int64_t score = 0;
            size_t index = 0;
        };
        std::vector<Scored> scored;
        for (size_t i = 0; i < opts.docs.size(); ++i) {
            const auto & doc = opts.docs[i];
            std::vector<std::string> title_tokens =
                unique_sorted(split_norm_tokens(normalize_text(doc.title)));
            std::vector<std::string> text_tokens =
                unique_sorted(split_norm_tokens(normalize_text(doc.text)));
            bool excluded = false;
            for (const auto & ex : req.exclude_terms) {
                if (vector_contains(title_tokens, ex) ||
                    vector_contains(text_tokens, ex)) {
                    excluded = true;
                    break;
                }
            }
            if (excluded) continue;
            int64_t title_hits = 0, text_hits = 0;
            for (const auto & term : qterms) {
                if (vector_contains(title_tokens, term)) ++title_hits;
                if (vector_contains(text_tokens, term)) ++text_hits;
            }
            int64_t lexical = title_hits * 2 + text_hits;
            if (lexical <= 0) continue;
            int64_t score = lexical * 1000LL + doc.provider_score;
            scored.push_back({score, i});
        }
        std::sort(scored.begin(), scored.end(),
                  [&opts](const Scored & a, const Scored & b) {
                      if (a.score != b.score) return a.score > b.score;
                      const auto & da = opts.docs[a.index];
                      const auto & db = opts.docs[b.index];
                      if (da.id != db.id) return da.id < db.id;
                      return da.url < db.url;
                  });

        uint32_t bytes = 0;
        for (const auto & s : scored) {
            if (resp.hits.size() >= req.max_results) break;
            const auto & doc = opts.docs[s.index];
            uint64_t hit_bytes = static_cast<uint64_t>(doc.title.size()) +
                                 static_cast<uint64_t>(doc.text.size());
            if (req.max_bytes > 0 && bytes + hit_bytes > req.max_bytes) {
                break;
            }
            SearchHit hit;
            hit.id = doc.id;
            hit.url = doc.url;
            hit.title = doc.title;
            hit.snippet = "";
            hit.text = doc.text;
            hit.published_ms = doc.published_ms;
            hit.rights = doc.rights;
            hit.provider_score = doc.provider_score;
            hit.bytes = 0;
            hit.content_sha256 =
                doc.content_sha256.empty() ? sha256_hex(doc.text)
                                           : doc.content_sha256;
            hit.claim_key = doc.claim_key;
            hit.claim_value = doc.claim_value;
            resp.hits.push_back(std::move(hit));
            bytes += static_cast<uint32_t>(hit_bytes);
        }
        resp.bytes_returned = bytes;
        return resp;
    };
    return adapter;
}

// -----------------------------------------------------------------------------
// Public: evidence span extraction and verification
// -----------------------------------------------------------------------------

std::vector<EvidenceSpan> extract_evidence_spans(const SearchResult & result,
                                                 const QueryPlan & plan,
                                                 const SpanConfig & config) {
    std::vector<EvidenceSpan> spans;
    const std::string & text = result.text;
    if (text.empty()) return spans;

    std::vector<std::vector<std::string>> phrase_tokens;
    for (const auto & ph : plan.phrases) {
        auto toks = unique_sorted(split_norm_tokens(ph));
        if (!toks.empty()) phrase_tokens.push_back(std::move(toks));
    }

    auto eval_span = [&](size_t start, size_t end) {
        while (start < end && is_space_ascii(static_cast<unsigned char>(text[start]))) {
            ++start;
        }
        while (end > start &&
               is_space_ascii(static_cast<unsigned char>(text[end - 1]))) {
            --end;
        }
        if (end <= start) return;
        size_t len = end - start;
        if (config.min_span_bytes > 0 && len < config.min_span_bytes) return;
        std::string span_text = text.substr(start, len);
        std::vector<std::string> toks =
            unique_sorted(split_norm_tokens(normalize_text(span_text)));
        std::vector<std::string> matched;
        for (const auto & term : plan.terms) {
            if (vector_contains(toks, term)) matched.push_back(term);
        }
        size_t phrase_hits = 0;
        for (const auto & pt : phrase_tokens) {
            bool all = true;
            for (const auto & t : pt) {
                if (!vector_contains(toks, t)) { all = false; break; }
            }
            if (all) ++phrase_hits;
        }
        if (config.require_term_match && !plan.terms.empty() &&
            matched.empty() && phrase_hits == 0) {
            return;
        }
        double term_cov = plan.terms.empty()
                              ? 0.0
                              : static_cast<double>(matched.size()) /
                                    static_cast<double>(plan.terms.size());
        double phrase_cov = phrase_tokens.empty()
                                ? 0.0
                                : static_cast<double>(phrase_hits) /
                                      static_cast<double>(phrase_tokens.size());
        double relevance = phrase_tokens.empty()
                               ? term_cov
                               : 0.70 * term_cov + 0.30 * phrase_cov;
        if (relevance < 0.0) relevance = 0.0;
        if (relevance > 1.0) relevance = 1.0;
        EvidenceSpan sp;
        sp.start = start;
        sp.end = end;
        sp.text = span_text;
        sp.span_sha256 = sha256_hex(span_text);
        sp.relevance = relevance;
        sp.matched_terms = matched;
        spans.push_back(std::move(sp));
    };

    size_t pos = 0;
    while (pos < text.size()) {
        size_t seg_start = pos;
        size_t seg_end = text.size();
        for (size_t i = pos; i < text.size(); ++i) {
            char c = text[i];
            if (c == '\n') {
                seg_end = i;
                pos = i + 1;
                break;
            }
            if (c == '.' || c == '!' || c == '?') {
                size_t next = i + 1;
                if (next == text.size() ||
                    is_space_ascii(static_cast<unsigned char>(text[next]))) {
                    seg_end = i + 1;
                    pos = next;
                    break;
                }
            }
            if (i + 1 == text.size()) {
                seg_end = text.size();
                pos = text.size();
            }
        }
        if (seg_end <= seg_start) continue;

        // Trim for splitting.
        size_t s = seg_start, e = seg_end;
        while (s < e && is_space_ascii(static_cast<unsigned char>(text[s]))) ++s;
        while (e > s && is_space_ascii(static_cast<unsigned char>(text[e - 1]))) --e;
        if (e <= s) continue;
        if (config.max_span_bytes == 0 || e - s <= config.max_span_bytes) {
            eval_span(s, e);
        } else {
            while (e > s && e - s > config.max_span_bytes) {
                size_t cut = s + config.max_span_bytes;
                size_t back = cut;
                while (back > s && !is_space_ascii(static_cast<unsigned char>(text[back]))) {
                    --back;
                }
                if (back <= s || back < s + config.max_span_bytes / 2) {
                    back = cut;
                }
                eval_span(s, back);
                s = back;
                while (s < e && is_space_ascii(static_cast<unsigned char>(text[s]))) ++s;
            }
            if (e > s) eval_span(s, e);
        }
    }

    std::sort(spans.begin(), spans.end(),
              [](const EvidenceSpan & a, const EvidenceSpan & b) {
                  if (a.relevance > b.relevance + 1e-12) return true;
                  if (a.relevance < b.relevance - 1e-12) return false;
                  if (a.start != b.start) return a.start < b.start;
                  return a.end < b.end;
              });
    if (spans.size() > config.max_spans_per_result) {
        spans.resize(config.max_spans_per_result);
    }
    return spans;
}

bool verify_span(const SearchResult & result, const EvidenceSpan & span) {
    if (span.start > span.end || span.end > result.text.size()) return false;
    std::string expected =
        result.text.substr(span.start, span.end - span.start);
    if (span.text != expected) return false;
    if (span.span_sha256 != sha256_hex(expected)) return false;
    return true;
}

bool verify_citation(const SearchResult & result, const Citation & citation) {
    if (citation.result_id != result.id) return false;
    if (citation.source_url != result.canonical_url) return false;
    if (citation.start > citation.end || citation.end > result.text.size()) {
        return false;
    }
    std::string expected =
        result.text.substr(citation.start, citation.end - citation.start);
    if (citation.quote != expected) return false;
    if (citation.span_sha256 != sha256_hex(expected)) return false;
    bool found_span = false;
    for (const auto & sp : result.spans) {
        if (sp.start == citation.start && sp.end == citation.end &&
            sp.span_sha256 == citation.span_sha256 &&
            sp.text == citation.quote) {
            found_span = true;
            break;
        }
    }
    return found_span;
}

bool verify_search_result(const SearchResult & result, std::string * reason) {
    auto fail = [&](const char * why) {
        if (reason) *reason = why;
        return false;
    };
    if (result.content_sha256 != sha256_hex(result.text)) {
        return fail("content-sha256-mismatch");
    }
    if (result.title_sha256 != sha256_hex(result.title)) {
        return fail("title-sha256-mismatch");
    }
    for (const auto & sp : result.spans) {
        if (!verify_span(result, sp)) return fail("span-mismatch");
    }
    if (reason) reason->clear();
    return true;
}

// -----------------------------------------------------------------------------
// Public: search pipeline
// -----------------------------------------------------------------------------

namespace {

std::string safe_receipt_text(std::string_view raw, size_t max_len) {
    GuardReport g = scan_text_guard("meta", raw);
    std::string s = g.blocked ? redact_guarded(raw, g) : std::string(raw);
    if (s.size() > max_len) s.resize(max_len);
    return s;
}

double freshness_for(uint64_t published_ms, uint64_t now_ms,
                     double half_life_ms, double unknown_freshness) {
    if (published_ms == 0) {
        if (unknown_freshness < 0.0) return 0.0;
        if (unknown_freshness > 1.0) return 1.0;
        return unknown_freshness;
    }
    if (now_ms == 0) return 0.5;
    if (published_ms >= now_ms) return 1.0;
    uint64_t age = now_ms - published_ms;
    if (half_life_ms <= 0.0) return age == 0 ? 1.0 : 0.0;
    double f = 1.0 / (1.0 + static_cast<double>(age) / half_life_ms);
    if (f < 0.0) f = 0.0;
    if (f > 1.0) f = 1.0;
    return f;
}

double trust_for(ProviderKind kind, const std::string & scheme,
                 SearchRights rights) {
    double t = 0.50;
    if (kind == ProviderKind::Workspace) t = 0.90;
    else if (kind == ProviderKind::Web) t = 0.55;
    else if (kind == ProviderKind::Tool) t = 0.50;
    if (scheme == "https") t += 0.05;
    if (scheme == "workspace") t += 0.05;
    if (rights == SearchRights::Permissive) t += 0.05;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    return t;
}

} // namespace

SearchRunResult run_search_plan(const SearchRunRequest & request) {
    SearchRunResult out;
    const SearchConfig & config = request.config;

    PlannerConfig planner_cfg = config.planner;
    if (config.budget.max_queries < planner_cfg.max_queries) {
        planner_cfg.max_queries = config.budget.max_queries;
    }
    out.plan = plan_query(request.query, planner_cfg);

    auto finalize_receipt = [&]() {
        out.results_returned = static_cast<uint32_t>(out.results.size());
        out.receipt_json = build_receipt_json(out);
        out.receipt_sha256 = sha256_hex(out.receipt_json);
    };

    if (out.plan.status != "OK") {
        out.status = out.plan.status;
        finalize_receipt();
        return out;
    }

    std::vector<Candidate> candidates;
    std::vector<std::vector<std::string>> candidate_token_sets;
    std::map<std::string, std::string> seen_urls;
    std::map<std::string, std::string> seen_hashes;
    std::map<std::string, int> seen_ids;
    uint32_t bytes_collected = 0;
    bool bytes_exhausted = false;
    bool time_exhausted = false;
    uint64_t elapsed_ms = 0;
    bool stop_processing = false;

    auto reject = [&](size_t input_index, const std::string & id,
                      const std::string & provider, const std::string & url,
                      Disposition disp, const std::string & reason) {
        RejectedResult rr;
        rr.input_index = input_index;
        rr.id = safe_receipt_text(id, 128);
        rr.provider = provider;
        rr.url = safe_receipt_text(url, 512);
        rr.disposition = disp;
        rr.reason = reason;
        out.rejected.push_back(std::move(rr));
    };

    auto handle_hit = [&](const SearchHit & hit, size_t input_index,
                          const std::string & provider_name,
                          ProviderKind provider_kind,
                          const std::string & subquery_digest) -> bool {
        // 1. Untrusted metadata/content guard (secrets, injection).
        GuardReport guard;
        auto merge_guard = [&](std::string_view field, std::string_view value) {
            GuardReport g = scan_text_guard(field, value);
            if (!g.blocked) return;
            guard.blocked = true;
            guard.has_secret = guard.has_secret || g.has_secret;
            guard.has_injection = guard.has_injection || g.has_injection;
            for (auto & m : g.markers) guard.markers.push_back(std::move(m));
            for (auto & r : g.reasons) guard.reasons.push_back(std::move(r));
        };
        merge_guard("id", hit.id);
        merge_guard("url", hit.url);
        merge_guard("title", hit.title);
        merge_guard("text", hit.text);
        merge_guard("snippet", hit.snippet);
        merge_guard("claim_key", hit.claim_key);
        merge_guard("claim_value", hit.claim_value);
        if (guard.blocked) {
            guard.reasons = unique_sorted(guard.reasons);
            Disposition disp = guard.has_injection ? Disposition::RejectedInjection
                                                   : Disposition::RejectedSecret;
            reject(input_index, hit.id, provider_name, hit.url, disp,
                   join_strings(guard.reasons, ","));
            return false;
        }

        // 2. URL policy.
        CanonicalUrl url = canonicalize_url(hit.url, config.allow_http);
        if (!url.valid) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedUrl, url.error);
            return false;
        }
        if (!url_allowed_for_provider(url, provider_kind, config.allow_http)) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedUrl, "scheme-not-allowed-for-source");
            return false;
        }

        // 3. Domain / source filters.
        for (const auto & blocked : config.blocked_domains) {
            if (domain_matches(url.host, blocked)) {
                reject(input_index, hit.id, provider_name, hit.url,
                       Disposition::RejectedDomain, "blocked-domain");
                return false;
            }
        }
        if (!config.allowed_domains.empty()) {
            bool allowed = false;
            for (const auto & d : config.allowed_domains) {
                if (domain_matches(url.host, d)) { allowed = true; break; }
            }
            if (!allowed) {
                reject(input_index, hit.id, provider_name, hit.url,
                       Disposition::RejectedDomain, "not-in-allowed-domains");
                return false;
            }
        }
        if (!out.plan.site_filters.empty()) {
            bool site_ok = false;
            for (const auto & d : out.plan.site_filters) {
                if (domain_matches(url.host, d)) { site_ok = true; break; }
            }
            if (!site_ok) {
                reject(input_index, hit.id, provider_name, hit.url,
                       Disposition::RejectedDomain, "site-filter");
                return false;
            }
        }

        // 4. Rights.
        bool export_allowed = false;
        if (hit.rights == SearchRights::Permissive) {
            export_allowed = true;
        } else if (hit.rights == SearchRights::ResearchOnly &&
                   config.allow_research_only) {
            export_allowed = false;
        } else {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedRights, rights_name(hit.rights));
            return false;
        }

        // 5. Recency.
        if (config.now_ms > 0 && hit.published_ms > config.now_ms) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedStale, "future-timestamp");
            return false;
        }
        if (config.require_published && hit.published_ms == 0) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedStale, "missing-published");
            return false;
        }
        if (config.max_age_ms > 0 && config.now_ms > 0 &&
            hit.published_ms > 0 &&
            config.now_ms - hit.published_ms > config.max_age_ms) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedStale, "older-than-max-age");
            return false;
        }

        // 6. Content presence and tamper assertions.
        std::string text = !hit.text.empty() ? hit.text : hit.snippet;
        if (text.empty()) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedEmpty, "empty-content");
            return false;
        }
        uint64_t actual_bytes = static_cast<uint64_t>(hit.title.size()) +
                                static_cast<uint64_t>(text.size());
        if (!hit.snippet.empty() && hit.snippet != text) {
            actual_bytes += static_cast<uint64_t>(hit.snippet.size());
        }
        if (actual_bytes > std::numeric_limits<uint32_t>::max()) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedBudget, "content-too-large");
            return false;
        }
        std::string text_sha = sha256_hex(text);
        if (!hit.content_sha256.empty() && hit.content_sha256 != text_sha) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedTamper, "content-sha256-mismatch");
            return false;
        }
        if (hit.bytes != 0 && hit.bytes != actual_bytes) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedTamper, "bytes-mismatch");
            return false;
        }

        // 7. Relevance against the planned query terms.
        SearchResult result;
        result.provider = provider_name;
        result.source_kind = provider_kind;
        result.subquery_digest = subquery_digest;
        result.canonical_url = url.canonical;
        result.domain = url.host;
        result.title = hit.title;
        result.snippet = hit.snippet;
        result.text = text;
        result.normalized_text = normalize_text(hit.title + " " + text);
        result.content_sha256 = text_sha;
        result.title_sha256 = sha256_hex(hit.title);
        result.rights = hit.rights;
        result.export_allowed = export_allowed;
        result.published_ms = hit.published_ms;
        result.fetched_ms = config.now_ms;
        result.bytes = static_cast<uint32_t>(actual_bytes);
        result.claim_key = hit.claim_key;
        result.claim_value = hit.claim_value;

        std::vector<std::string> title_tokens =
            unique_sorted(split_norm_tokens(normalize_text(hit.title)));
        std::vector<std::string> body_tokens =
            unique_sorted(split_norm_tokens(normalize_text(text)));
        size_t body_matched = 0, title_matched = 0;
        for (const auto & term : out.plan.terms) {
            bool in_body = vector_contains(body_tokens, term);
            bool in_title = vector_contains(title_tokens, term);
            if (in_body || in_title) result.matched_terms.push_back(term);
            if (in_body) ++body_matched;
            if (in_title) ++title_matched;
        }
        double body_cov = out.plan.terms.empty()
                              ? 0.0
                              : static_cast<double>(body_matched) /
                                    static_cast<double>(out.plan.terms.size());
        double title_cov = out.plan.terms.empty()
                               ? 0.0
                               : static_cast<double>(title_matched) /
                                     static_cast<double>(out.plan.terms.size());
        double phrase_cov = 0.0;
        if (!out.plan.phrases.empty()) {
            size_t phrase_hits = 0;
            for (const auto & ph : out.plan.phrases) {
                auto pt = unique_sorted(split_norm_tokens(ph));
                bool all = !pt.empty();
                for (const auto & t : pt) {
                    if (!vector_contains(body_tokens, t)) { all = false; break; }
                }
                if (all) ++phrase_hits;
            }
            phrase_cov = static_cast<double>(phrase_hits) /
                         static_cast<double>(out.plan.phrases.size());
        }
        double relevance = 0.0;
        if (out.plan.phrases.empty()) {
            relevance = 0.80 * body_cov + 0.20 * title_cov;
        } else {
            relevance = 0.60 * body_cov + 0.15 * title_cov + 0.25 * phrase_cov;
        }
        if (relevance < 0.0) relevance = 0.0;
        if (relevance > 1.0) relevance = 1.0;
        if (relevance < config.min_relevance) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedLowRelevance, "relevance-below-min");
            return false;
        }
        result.relevance = relevance;
        result.freshness = freshness_for(hit.published_ms, config.now_ms,
                                         config.freshness_half_life_ms,
                                         config.unknown_freshness);
        result.trust = trust_for(provider_kind, url.scheme, hit.rights);
        result.base_score = config.w_relevance * result.relevance +
                            config.w_freshness * result.freshness +
                            config.w_trust * result.trust;
        result.final_score = result.base_score;

        // 8. Unique result id.
        std::string rid = hit.id.empty()
                              ? ("hit-" + std::to_string(input_index))
                              : hit.id;
        int collision = seen_ids[rid];
        if (collision > 0) {
            rid += "@" + std::to_string(collision + 1);
        }
        seen_ids[rid] += 1;
        result.id = rid;

        // 9. Dedup: canonical URL, content hash, near-duplicate body.
        auto it_url = seen_urls.find(url.canonical);
        if (it_url != seen_urls.end()) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedDuplicate,
                   "duplicate-url:of:" + it_url->second);
            return false;
        }
        auto it_sha = seen_hashes.find(text_sha);
        if (it_sha != seen_hashes.end()) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedDuplicate,
                   "duplicate-content:of:" + it_sha->second);
            return false;
        }
        std::vector<std::string> cand_tokens =
            unique_sorted(split_norm_tokens(result.normalized_text));
        if (config.near_duplicate_jaccard > 0.0 &&
            config.near_duplicate_jaccard <= 1.0) {
            for (size_t i = 0; i < candidates.size(); ++i) {
                double j = jaccard_sets(cand_tokens, candidate_token_sets[i]);
                if (j >= config.near_duplicate_jaccard) {
                    reject(input_index, hit.id, provider_name, hit.url,
                           Disposition::RejectedDuplicate,
                           "near-duplicate:of:" + candidates[i].result.id);
                    return false;
                }
            }
        }

        // 10. Byte budget (only after duplicate/content checks).
        if (bytes_collected + result.bytes > config.budget.max_bytes) {
            reject(input_index, hit.id, provider_name, hit.url,
                   Disposition::RejectedBudget, "max-bytes");
            bytes_exhausted = true;
            out.budget_exhausted = true;
            stop_processing = true;
            return true;
        }
        bytes_collected += result.bytes;

        // 11. Accept candidate into the pre-ranking pool.
        seen_urls[url.canonical] = result.id;
        seen_hashes[text_sha] = result.id;
        candidate_token_sets.push_back(std::move(cand_tokens));
        Candidate cand;
        cand.result = std::move(result);
        cand.input_index = input_index;
        candidates.push_back(std::move(cand));
        return false;
    };

    // Provider execution loop.
    if (config.budget.max_provider_calls == 0) {
        out.budget_exhausted = true;
    }
    for (const auto & sq : out.plan.subqueries) {
        if (stop_processing) break;
        if (out.provider_calls.size() >= config.budget.max_provider_calls) {
            out.budget_exhausted = true;
            break;
        }
        if (config.budget.max_time_ms > 0 &&
            elapsed_ms >= config.budget.max_time_ms) {
            time_exhausted = true;
            out.budget_exhausted = true;
            break;
        }
        for (const auto & adapter : request.providers) {
            if (stop_processing) break;
            if (!provider_enabled(config, adapter.kind)) continue;
            if (!adapter.query) continue;
            if (out.provider_calls.size() >= config.budget.max_provider_calls) {
                out.budget_exhausted = true;
                stop_processing = true;
                break;
            }
            if (config.budget.max_time_ms > 0 &&
                elapsed_ms >= config.budget.max_time_ms) {
                time_exhausted = true;
                out.budget_exhausted = true;
                stop_processing = true;
                break;
            }

            SearchRequest sreq;
            sreq.provider = adapter.name;
            sreq.kind = adapter.kind;
            sreq.query_text = sq.text;
            sreq.subquery_digest = sq.digest;
            sreq.plan_digest = out.plan.digest;
            sreq.max_results = config.budget.max_results_per_query;
            sreq.max_bytes = config.budget.max_bytes > bytes_collected
                                 ? config.budget.max_bytes - bytes_collected
                                 : 0;
            if (config.budget.max_time_ms > 0) {
                sreq.timeout_ms = elapsed_ms < config.budget.max_time_ms
                                      ? config.budget.max_time_ms - elapsed_ms
                                      : 0;
            } else {
                sreq.timeout_ms = 0;
            }
            sreq.site_filters = out.plan.site_filters;
            sreq.exclude_terms = out.plan.exclude_terms;

            SearchResponse resp;
            std::string call_status = "OK";
            try {
                resp = adapter.query(sreq);
                call_status = resp.status.empty() ? "RED:provider-empty-status"
                                                  : resp.status;
            } catch (...) {
                resp = SearchResponse{};
                resp.status = "RED:provider-exception";
                call_status = resp.status;
            }
            ProviderCallRecord rec;
            rec.provider = adapter.name;
            rec.kind = adapter.kind;
            rec.subquery_digest = sq.digest;
            rec.status = call_status;
            rec.hits = static_cast<uint32_t>(resp.hits.size());
            rec.bytes = resp.bytes_returned;
            rec.elapsed_ms = resp.elapsed_ms;
            out.provider_calls.push_back(std::move(rec));

            elapsed_ms += resp.elapsed_ms;
            if (call_status != "OK") {
                continue;
            }
            if (config.budget.max_time_ms > 0 &&
                elapsed_ms > config.budget.max_time_ms) {
                time_exhausted = true;
                out.budget_exhausted = true;
                stop_processing = true;
                break;
            }

            uint32_t hit_in_call = 0;
            for (const auto & hit : resp.hits) {
                if (stop_processing) break;
                size_t input_index = out.hits_seen;
                ++out.hits_seen;
                ++hit_in_call;
                if (hit_in_call > sreq.max_results) {
                    reject(input_index, hit.id, adapter.name, hit.url,
                           Disposition::RejectedBudget,
                           "per-query-max-results");
                    continue;
                }
                handle_hit(hit, input_index, adapter.name, adapter.kind,
                           sq.digest);
            }
        }
    }
    out.elapsed_ms = elapsed_ms;

    // Conflict detection by normalized claim key fail-closed.
    std::vector<bool> conflicting(candidates.size(), false);
    {
        std::map<std::string, std::map<std::string, std::vector<size_t>>> groups;
        for (size_t i = 0; i < candidates.size(); ++i) {
            std::string key =
                lower_ascii(trim_ascii(candidates[i].result.claim_key));
            if (key.empty()) continue;
            std::string value = normalize_text(candidates[i].result.claim_value);
            groups[key][value].push_back(i);
        }
        for (const auto & key_entry : groups) {
            const std::string & key = key_entry.first;
            const auto & value_map = key_entry.second;
            if (value_map.size() <= 1) continue;
            ConflictRecord rec;
            rec.claim_key = key;
            rec.status = "RED:conflict:" + key;
            for (const auto & val_entry : value_map) {
                rec.values.push_back(val_entry.first);
                for (size_t idx : val_entry.second) {
                    conflicting[idx] = true;
                    rec.result_ids.push_back(candidates[idx].result.id);
                }
            }
            // result_ids in candidate encounter order for determinism.
            std::vector<std::string> ordered_ids;
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (!conflicting[i]) continue;
                std::string k =
                    lower_ascii(trim_ascii(candidates[i].result.claim_key));
                if (k == key) ordered_ids.push_back(candidates[i].result.id);
            }
            rec.result_ids = std::move(ordered_ids);
            out.conflicts.push_back(std::move(rec));
        }
    }

    std::vector<Candidate> survivors;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (conflicting[i]) {
            reject(candidates[i].input_index, candidates[i].result.id,
                   candidates[i].result.provider,
                   candidates[i].result.canonical_url,
                   Disposition::RejectedConflict,
                   "conflict:" +
                       lower_ascii(trim_ascii(
                           candidates[i].result.claim_key)));
            continue;
        }
        survivors.push_back(std::move(candidates[i]));
    }

    // Greedy ranking with source/domain diversity.
    const size_t n = survivors.size();
    std::vector<bool> selected(n, false);
    std::map<std::string, uint32_t> domain_counts;
    std::map<std::string, uint32_t> provider_counts;
    std::vector<size_t> selected_order;
    while (selected_order.size() < config.budget.max_results) {
        size_t best = n;
        double best_adj = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (selected[i]) continue;
            const auto & r = survivors[i].result;
            if (config.max_per_domain > 0) {
                auto itd = domain_counts.find(r.domain);
                if (itd != domain_counts.end() &&
                    itd->second >= config.max_per_domain) {
                    continue;
                }
            }
            double adj = r.base_score -
                         config.domain_repetition_penalty *
                             static_cast<double>(domain_counts[r.domain]) -
                         config.provider_repetition_penalty *
                             static_cast<double>(provider_counts[r.provider]);
            bool take = false;
            if (best == n) {
                take = true;
            } else if (adj > best_adj + 1e-12) {
                take = true;
            } else if (std::fabs(adj - best_adj) <= 1e-12) {
                const auto & b = survivors[best].result;
                if (r.canonical_url != b.canonical_url) {
                    take = r.canonical_url < b.canonical_url;
                } else if (r.id != b.id) {
                    take = r.id < b.id;
                } else {
                    take = r.content_sha256 < b.content_sha256;
                }
            }
            if (take) {
                best = i;
                best_adj = adj;
            }
        }
        if (best == n) break;
        selected[best] = true;
        selected_order.push_back(best);
        survivors[best].result.final_score = best_adj;
        domain_counts[survivors[best].result.domain] += 1;
        provider_counts[survivors[best].result.provider] += 1;
    }

    for (size_t i = 0; i < n; ++i) {
        if (selected[i]) continue;
        bool diversity = false;
        if (config.max_per_domain > 0) {
            auto itd = domain_counts.find(survivors[i].result.domain);
            if (itd != domain_counts.end() &&
                itd->second >= config.max_per_domain) {
                diversity = true;
            }
        }
        reject(survivors[i].input_index, survivors[i].result.id,
               survivors[i].result.provider,
               survivors[i].result.canonical_url,
               diversity ? Disposition::RejectedDiversity
                         : Disposition::RejectedBudget,
               diversity ? "max-per-domain" : "max-results");
    }

    out.results.reserve(selected_order.size());
    for (size_t idx : selected_order) {
        out.results.push_back(std::move(survivors[idx].result));
    }

    // Evidence spans and citations on the final ranked results.
    for (auto & res : out.results) {
        std::vector<EvidenceSpan> raw_spans;
        if (config.span_hook) {
            raw_spans = config.span_hook(res, out.plan, config.span);
        } else {
            raw_spans = extract_evidence_spans(res, out.plan, config.span);
        }
        std::vector<EvidenceSpan> clean;
        for (auto & sp : raw_spans) {
            if (sp.start > sp.end || sp.end > res.text.size()) continue;
            std::string expected =
                res.text.substr(sp.start, sp.end - sp.start);
            if (!sp.text.empty() && sp.text != expected) continue;
            sp.text = expected;
            std::string expected_sha = sha256_hex(expected);
            if (!sp.span_sha256.empty() && sp.span_sha256 != expected_sha) {
                continue;
            }
            sp.span_sha256 = expected_sha;
            if (sp.relevance < 0.0) sp.relevance = 0.0;
            if (sp.relevance > 1.0) sp.relevance = 1.0;
            clean.push_back(std::move(sp));
            if (config.span.max_spans_per_result > 0 &&
                clean.size() >= config.span.max_spans_per_result) {
                break;
            }
        }
        res.spans = std::move(clean);
    }
    for (const auto & res : out.results) {
        for (const auto & sp : res.spans) {
            Citation c;
            c.label = "[" + std::to_string(out.citations.size() + 1) + "]";
            c.result_id = res.id;
            c.source_url = res.canonical_url;
            c.title = res.title;
            c.start = sp.start;
            c.end = sp.end;
            c.quote = sp.text;
            c.span_sha256 = sp.span_sha256;
            c.relevance = sp.relevance;
            c.export_allowed = res.export_allowed;
            out.citations.push_back(std::move(c));
        }
    }

    out.bytes_collected = bytes_collected;

    // Typed status.
    if (!out.conflicts.empty()) {
        std::string keys;
        for (size_t i = 0; i < out.conflicts.size(); ++i) {
            if (i != 0) keys.push_back(',');
            keys.append(out.conflicts[i].claim_key);
        }
        out.status = "RED:conflict:" + keys;
    } else if (!out.results.empty()) {
        out.status = "OK";
    } else {
        bool guard_rejected = false, tamper_rejected = false;
        for (const auto & r : out.rejected) {
            if (r.disposition == Disposition::RejectedInjection ||
                r.disposition == Disposition::RejectedSecret) {
                guard_rejected = true;
            }
            if (r.disposition == Disposition::RejectedTamper) {
                tamper_rejected = true;
            }
        }
        if (time_exhausted) {
            out.status = "NODATA:budget-time";
        } else if (bytes_exhausted) {
            out.status = "NODATA:budget-bytes";
        } else if (guard_rejected) {
            out.status = "RED:guard";
        } else if (tamper_rejected) {
            out.status = "RED:tamper";
        } else if (out.hits_seen == 0) {
            out.status = "NODATA:no-evidence";
        } else {
            out.status = "NODATA:no-accepted-evidence";
        }
    }

    finalize_receipt();
    return out;
}

// -----------------------------------------------------------------------------
// Public: canonical receipt and integrity verification
// -----------------------------------------------------------------------------

std::string build_receipt_json(const SearchRunResult & result) {
    std::string o;
    o.reserve(2048);
    o.push_back('{');
    bool first = true;

    json_key(o, first, "budget_exhausted");
    json_bool(o, result.budget_exhausted);

    json_key(o, first, "bytes_collected");
    o.append(std::to_string(result.bytes_collected));

    json_key(o, first, "citations");
    o.push_back('[');
    for (size_t i = 0; i < result.citations.size(); ++i) {
        if (i != 0) o.push_back(',');
        const auto & c = result.citations[i];
        o.push_back('{');
        bool cf = true;
        json_key(o, cf, "end"); o.append(std::to_string(c.end));
        json_key(o, cf, "export_allowed"); json_bool(o, c.export_allowed);
        json_key(o, cf, "label"); json_str(o, c.label);
        json_key(o, cf, "quote_sha256"); json_str(o, c.span_sha256);
        json_key(o, cf, "relevance_bp"); o.append(std::to_string(score_to_bp(c.relevance)));
        json_key(o, cf, "result_id"); json_str(o, c.result_id);
        json_key(o, cf, "source_url"); json_str(o, c.source_url);
        json_key(o, cf, "start"); o.append(std::to_string(c.start));
        o.push_back('}');
    }
    o.push_back(']');

    json_key(o, first, "conflicts");
    o.push_back('[');
    for (size_t i = 0; i < result.conflicts.size(); ++i) {
        if (i != 0) o.push_back(',');
        const auto & c = result.conflicts[i];
        o.push_back('{');
        bool cf = true;
        json_key(o, cf, "claim_key"); json_str(o, c.claim_key);
        json_key(o, cf, "result_ids"); json_str_array(o, c.result_ids);
        json_key(o, cf, "status"); json_str(o, c.status);
        json_key(o, cf, "values"); json_str_array(o, c.values);
        o.push_back('}');
    }
    o.push_back(']');

    json_key(o, first, "elapsed_ms");
    o.append(std::to_string(result.elapsed_ms));

    json_key(o, first, "hits_seen");
    o.append(std::to_string(result.hits_seen));

    json_key(o, first, "plan");
    {
        const auto & p = result.plan;
        o.push_back('{');
        bool pf = true;
        json_key(o, pf, "digest"); json_str(o, p.digest);
        json_key(o, pf, "dropped");
        o.push_back('[');
        for (size_t i = 0; i < p.dropped.size(); ++i) {
            if (i != 0) o.push_back(',');
            const auto & d = p.dropped[i];
            o.push_back('{');
            bool df = true;
            json_key(o, df, "kind"); json_str(o, subquery_kind_name(d.kind));
            json_key(o, df, "reason"); json_str(o, d.reason);
            json_key(o, df, "text"); json_str(o, d.text);
            o.push_back('}');
        }
        o.push_back(']');
        json_key(o, pf, "entities"); json_str_array(o, p.entities);
        json_key(o, pf, "exclude_terms"); json_str_array(o, p.exclude_terms);
        json_key(o, pf, "normalized"); json_str(o, p.normalized);
        json_key(o, pf, "original"); json_str(o, p.original);
        json_key(o, pf, "phrases"); json_str_array(o, p.phrases);
        json_key(o, pf, "recency_intent"); json_bool(o, p.recency_intent);
        json_key(o, pf, "recency_reason"); json_str(o, p.recency_reason);
        json_key(o, pf, "site_filters"); json_str_array(o, p.site_filters);
        json_key(o, pf, "status"); json_str(o, p.status);
        json_key(o, pf, "subqueries");
        o.push_back('[');
        for (size_t i = 0; i < p.subqueries.size(); ++i) {
            if (i != 0) o.push_back(',');
            const auto & sq = p.subqueries[i];
            o.push_back('{');
            bool sf = true;
            json_key(o, sf, "digest"); json_str(o, sq.digest);
            json_key(o, sf, "id"); o.append(std::to_string(sq.id));
            json_key(o, sf, "kind"); json_str(o, subquery_kind_name(sq.kind));
            json_key(o, sf, "required"); json_bool(o, sq.required);
            json_key(o, sf, "terms"); json_str_array(o, sq.terms);
            json_key(o, sf, "text"); json_str(o, sq.text);
            o.push_back('}');
        }
        o.push_back(']');
        json_key(o, pf, "terms"); json_str_array(o, p.terms);
        o.push_back('}');
    }

    json_key(o, first, "provider_calls");
    o.push_back('[');
    for (size_t i = 0; i < result.provider_calls.size(); ++i) {
        if (i != 0) o.push_back(',');
        const auto & pc = result.provider_calls[i];
        o.push_back('{');
        bool cf = true;
        json_key(o, cf, "bytes"); o.append(std::to_string(pc.bytes));
        json_key(o, cf, "elapsed_ms"); o.append(std::to_string(pc.elapsed_ms));
        json_key(o, cf, "hits"); o.append(std::to_string(pc.hits));
        json_key(o, cf, "kind"); json_str(o, provider_kind_name(pc.kind));
        json_key(o, cf, "provider"); json_str(o, pc.provider);
        json_key(o, cf, "status"); json_str(o, pc.status);
        json_key(o, cf, "subquery_digest"); json_str(o, pc.subquery_digest);
        o.push_back('}');
    }
    o.push_back(']');

    json_key(o, first, "receipt_version");
    json_str(o, "r207-v1");

    json_key(o, first, "rejected");
    o.push_back('[');
    for (size_t i = 0; i < result.rejected.size(); ++i) {
        if (i != 0) o.push_back(',');
        const auto & rr = result.rejected[i];
        o.push_back('{');
        bool rf = true;
        json_key(o, rf, "disposition"); json_str(o, disposition_name(rr.disposition));
        json_key(o, rf, "id"); json_str(o, rr.id);
        json_key(o, rf, "input_index"); o.append(std::to_string(rr.input_index));
        json_key(o, rf, "provider"); json_str(o, rr.provider);
        json_key(o, rf, "reason"); json_str(o, rr.reason);
        json_key(o, rf, "url"); json_str(o, rr.url);
        o.push_back('}');
    }
    o.push_back(']');

    json_key(o, first, "results");
    o.push_back('[');
    for (size_t i = 0; i < result.results.size(); ++i) {
        if (i != 0) o.push_back(',');
        const auto & r = result.results[i];
        o.push_back('{');
        bool rf = true;
        json_key(o, rf, "base_score_bp"); o.append(std::to_string(score_to_bp(r.base_score)));
        json_key(o, rf, "bytes"); o.append(std::to_string(r.bytes));
        json_key(o, rf, "canonical_url"); json_str(o, r.canonical_url);
        json_key(o, rf, "claim_key"); json_str(o, r.claim_key);
        json_key(o, rf, "claim_value"); json_str(o, r.claim_value);
        json_key(o, rf, "content_sha256"); json_str(o, r.content_sha256);
        json_key(o, rf, "domain"); json_str(o, r.domain);
        json_key(o, rf, "export_allowed"); json_bool(o, r.export_allowed);
        json_key(o, rf, "final_score_bp"); o.append(std::to_string(score_to_bp(r.final_score)));
        json_key(o, rf, "freshness_bp"); o.append(std::to_string(score_to_bp(r.freshness)));
        json_key(o, rf, "id"); json_str(o, r.id);
        json_key(o, rf, "provider"); json_str(o, r.provider);
        json_key(o, rf, "published_ms"); o.append(std::to_string(r.published_ms));
        json_key(o, rf, "relevance_bp"); o.append(std::to_string(score_to_bp(r.relevance)));
        json_key(o, rf, "rights"); json_str(o, rights_name(r.rights));
        json_key(o, rf, "source_kind"); json_str(o, provider_kind_name(r.source_kind));
        json_key(o, rf, "spans");
        o.push_back('[');
        for (size_t k = 0; k < r.spans.size(); ++k) {
            if (k != 0) o.push_back(',');
            const auto & sp = r.spans[k];
            o.push_back('{');
            bool sf = true;
            json_key(o, sf, "end"); o.append(std::to_string(sp.end));
            json_key(o, sf, "relevance_bp"); o.append(std::to_string(score_to_bp(sp.relevance)));
            json_key(o, sf, "span_sha256"); json_str(o, sp.span_sha256);
            json_key(o, sf, "start"); o.append(std::to_string(sp.start));
            o.push_back('}');
        }
        o.push_back(']');
        json_key(o, rf, "subquery_digest"); json_str(o, r.subquery_digest);
        json_key(o, rf, "title_sha256"); json_str(o, r.title_sha256);
        json_key(o, rf, "trust_bp"); o.append(std::to_string(score_to_bp(r.trust)));
        o.push_back('}');
    }
    o.push_back(']');

    json_key(o, first, "results_returned");
    o.append(std::to_string(result.results_returned));

    json_key(o, first, "status");
    json_str(o, result.status);

    o.push_back('}');
    return o;
}

IntegrityReport verify_receipt(const SearchRunResult & result) {
    IntegrityReport rep;
    if (result.receipt_json.empty() || result.receipt_sha256.empty()) {
        rep.ok = false;
        rep.status = "RED:tamper-receipt";
        rep.reason = "missing-receipt";
        return rep;
    }
    if (sha256_hex(result.receipt_json) != result.receipt_sha256) {
        rep.ok = false;
        rep.status = "RED:tamper-receipt";
        rep.reason = "receipt-sha256-mismatch";
        return rep;
    }
    std::string rebuilt = build_receipt_json(result);
    if (rebuilt != result.receipt_json) {
        rep.ok = false;
        rep.status = "RED:tamper-receipt";
        rep.reason = "receipt-json-mismatch";
        return rep;
    }
    rep.ok = true;
    rep.status = "OK";
    return rep;
}

IntegrityReport verify_run(const SearchRunResult & result) {
    IntegrityReport rep;
    std::string expected_plan_digest = compute_plan_digest(result.plan);
    if (expected_plan_digest != result.plan.digest) {
        rep.ok = false;
        rep.status = "RED:tamper-plan";
        rep.reason = "plan-digest-mismatch";
        return rep;
    }
    rep = verify_receipt(result);
    if (!rep.ok) return rep;
    for (const auto & r : result.results) {
        std::string why;
        if (!verify_search_result(r, &why)) {
            rep.ok = false;
            rep.status = "RED:tamper-result";
            rep.reason = why;
            return rep;
        }
    }
    for (const auto & c : result.citations) {
        const SearchResult * match = nullptr;
        for (const auto & r : result.results) {
            if (r.id == c.result_id) {
                match = &r;
                break;
            }
        }
        if (!match || !verify_citation(*match, c)) {
            rep.ok = false;
            rep.status = "RED:tamper-citation";
            rep.reason = "citation-span-mismatch";
            return rep;
        }
    }
    rep.ok = true;
    rep.status = "OK";
    return rep;
}

} // namespace search_plan
} // namespace cyber_llama
