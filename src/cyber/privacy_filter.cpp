// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module privacy_filter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// cyber-llama deterministic privacy / PII / secret redaction prototype (R184).
// Clean-room C++17 implementation; synthetic fixtures live in the unit test.
// Classical scalar CPU only: no quantum, plasma or physical-spacetime claim.

#include "cyber_llama/privacy_filter.hpp"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <regex>
#include <utility>

namespace cyber_llama {
namespace privacy_filter {

// ===========================================================================
// SHA-256 (self-contained FIPS 180-4)
// ===========================================================================

namespace {

uint32_t rotr32(uint32_t value, uint32_t count) noexcept {
    return (value >> count) | (value << (32u - count));
}

const uint32_t kSha256K[64] = {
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

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (size_t i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (size_t i = 16; i < 64; ++i) {
        const uint32_t s0 =
            rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 =
            rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (size_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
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

int hex_value(char c) noexcept {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

bool is_hex(char c) noexcept { return hex_value(c) >= 0; }

} // namespace

std::string sha256_hex(std::string_view data) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t pos = 0;
    while (data.size() - pos >= 64) {
        sha256_compress(state,
                        reinterpret_cast<const uint8_t *>(data.data() + pos));
        pos += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = data.size() - pos;
    for (size_t i = 0; i < rem; ++i) {
        tail[i] = uint8_t(data[pos + i]);
    }
    tail[rem] = 0x80u;
    const size_t total = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bit_len = uint64_t(data.size()) * 8u;
    for (size_t i = 0; i < 8; ++i) {
        tail[total - 1 - i] = uint8_t((bit_len >> (8 * i)) & 0xffu);
    }
    sha256_compress(state, tail);
    if (total == 128) {
        sha256_compress(state, tail + 64);
    }
    static const char *const kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (size_t i = 0; i < 8; ++i) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHex[(state[i] >> uint32_t(shift)) & 0xfu]);
        }
    }
    return out;
}

// ===========================================================================
// Names / tokens / statuses
// ===========================================================================

namespace {

struct StatusEntry {
    Status status;
    const char *name;
    const char *token;
};

const StatusEntry kStatuses[] = {
    {Status::Ok, "Ok", "OK"},
    {Status::NoDataEmpty, "NoDataEmpty", "NODATA:empty"},
    {Status::NoDataNoRules, "NoDataNoRules", "NODATA:no-rules"},
    {Status::NoDataAbsent, "NoDataAbsent", "NODATA:absent"},
    {Status::RedMalformed, "RedMalformed", "RED:malformed"},
    {Status::RedSchema, "RedSchema", "RED:schema"},
    {Status::RedLimit, "RedLimit", "RED:limit"},
    {Status::RedDepth, "RedDepth", "RED:depth"},
    {Status::RedTamper, "RedTamper", "RED:tamper"},
    {Status::RedDenied, "RedDenied", "RED:denied"},
};

} // namespace

const char *status_name(Status status) noexcept {
    for (const StatusEntry &entry : kStatuses) {
        if (entry.status == status) {
            return entry.name;
        }
    }
    return "Unknown";
}

const char *status_token(Status status) noexcept {
    for (const StatusEntry &entry : kStatuses) {
        if (entry.status == status) {
            return entry.token;
        }
    }
    return "RED:unknown";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }

bool status_is_nodata(Status status) noexcept {
    return status == Status::NoDataEmpty || status == Status::NoDataNoRules ||
           status == Status::NoDataAbsent;
}

bool status_is_red(Status status) noexcept {
    return static_cast<int32_t>(status) <= static_cast<int32_t>(Status::RedMalformed);
}

const char *execution_class() noexcept { return "classical-cpu-deterministic"; }

const char *scope_note() noexcept {
    return "R184 synthetic privacy-filter prototype: classical scalar CPU, "
           "spans and digests only, no live inference or production call path.";
}

const char *rule_name(Rule rule) noexcept {
    switch (rule) {
    case Rule::PrivateKey:
        return "private-key";
    case Rule::Credential:
        return "credential";
    case Rule::ApiKey:
        return "api-key";
    case Rule::Email:
        return "email";
    case Rule::PaymentCard:
        return "payment-card";
    case Rule::Ssn:
        return "ssn";
    case Rule::IpAddress:
        return "ip-address";
    case Rule::Phone:
        return "phone";
    case Rule::Path:
        return "path";
    case Rule::Username:
        return "username";
    }
    return "unknown";
}

bool rule_from_name(std::string_view name, Rule *out) noexcept {
    if (out == nullptr) {
        return false;
    }
    static const Rule kRules[] = {
        Rule::PrivateKey, Rule::Credential, Rule::ApiKey,   Rule::Email,
        Rule::PaymentCard, Rule::Ssn,       Rule::IpAddress, Rule::Phone,
        Rule::Path,        Rule::Username,
    };
    for (Rule rule : kRules) {
        const char *candidate = rule_name(rule);
        if (name == candidate) {
            *out = rule;
            return true;
        }
    }
    return false;
}

const char *action_name(Action action) noexcept {
    switch (action) {
    case Action::Allow:
        return "allow";
    case Action::Redact:
        return "redact";
    case Action::Hash:
        return "hash";
    case Action::Deny:
        return "deny";
    }
    return "unknown";
}

bool action_from_name(std::string_view name, Action *out) noexcept {
    if (out == nullptr) {
        return false;
    }
    static const Action kActions[] = {Action::Allow, Action::Redact, Action::Hash,
                                     Action::Deny};
    for (Action action : kActions) {
        if (name == action_name(action)) {
            *out = action;
            return true;
        }
    }
    return false;
}

const char *export_policy_name(ExportPolicy policy) noexcept {
    switch (policy) {
    case ExportPolicy::Public:
        return "public";
    case ExportPolicy::Internal:
        return "internal";
    case ExportPolicy::Quarantine:
        return "quarantine";
    }
    return "unknown";
}

bool export_policy_from_name(std::string_view name, ExportPolicy *out) noexcept {
    if (out == nullptr) {
        return false;
    }
    static const ExportPolicy kPolicies[] = {ExportPolicy::Public,
                                            ExportPolicy::Internal,
                                            ExportPolicy::Quarantine};
    for (ExportPolicy policy : kPolicies) {
        if (name == export_policy_name(policy)) {
            *out = policy;
            return true;
        }
    }
    return false;
}

// ===========================================================================
// Character classes, entropy, Luhn
// ===========================================================================

namespace {

bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

bool is_alpha(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_alnum(char c) noexcept { return is_alpha(c) || is_digit(c); }

bool is_token_char(char c) noexcept {
    return is_alnum(c) || c == '_' || c == '-' || c == '.' || c == '+' ||
           c == '/' || c == '=';
}

bool is_email_local_char(char c) noexcept {
    return is_alnum(c) || c == '.' || c == '_' || c == '%' || c == '+' ||
           c == '-';
}

bool is_path_char(char c) noexcept {
    return is_alnum(c) || c == '/' || c == '\\' || c == '.' || c == '_' ||
           c == '-' || c == '~';
}

bool match_ci(std::string_view text, size_t pos, std::string_view literal) noexcept {
    if (pos > text.size() || literal.size() > text.size() - pos) {
        return false;
    }
    for (size_t i = 0; i < literal.size(); ++i) {
        char a = text[pos + i];
        char b = literal[i];
        if (a >= 'A' && a <= 'Z') {
            a = char(a - 'A' + 'a');
        }
        if (b >= 'A' && b <= 'Z') {
            b = char(b - 'A' + 'a');
        }
        if (a != b) {
            return false;
        }
    }
    return true;
}

bool scheme_is(std::string_view scheme, std::string_view literal) noexcept {
    return scheme.size() == literal.size() && match_ci(scheme, 0, literal);
}

// Fixed-point log2: x is Q16 (x / 65536), x >= 1.0. Returns Q16.
uint64_t log2_q16(uint64_t x) noexcept {
    uint64_t result = 0;
    const uint64_t two = uint64_t(2) << 16;
    while (x >= two) {
        x >>= 1;
        result += 65536u;
    }
    for (int i = 0; i < 16; ++i) {
        x = (x * x) >> 16; // x < 2^17, so x*x < 2^34
        if (x >= two) {
            x >>= 1;
            result += uint64_t(1) << (15 - i);
        }
    }
    return result;
}

uint64_t log2_milli(uint64_t v) noexcept {
    return (log2_q16(v << 16) * 1000u) >> 16;
}

} // namespace

uint64_t shannon_entropy_millibits(std::string_view data) noexcept {
    if (data.empty()) {
        return 0;
    }
    uint64_t counts[256] = {};
    for (unsigned char c : data) {
        ++counts[c];
    }
    const uint64_t n = data.size();
    const uint64_t log_n = log2_milli(n);
    uint64_t total = 0;
    for (uint64_t count : counts) {
        if (count != 0) {
            total += count * (log_n - log2_milli(count));
        }
    }
    return total;
}

uint32_t entropy_millibits_per_char(std::string_view data) noexcept {
    if (data.empty()) {
        return 0;
    }
    return uint32_t(shannon_entropy_millibits(data) / data.size());
}

uint64_t estimated_entropy_bits(std::string_view data) noexcept {
    return shannon_entropy_millibits(data) / 1000u;
}

bool luhn_valid(std::string_view digits) noexcept {
    int sum = 0;
    bool double_digit = false;
    size_t count = 0;
    for (size_t i = digits.size(); i-- > 0;) {
        const char c = digits[i];
        if (c < '0' || c > '9') {
            continue;
        }
        int value = c - '0';
        if (double_digit) {
            value *= 2;
            if (value > 9) {
                value -= 9;
            }
        }
        sum += value;
        double_digit = !double_digit;
        ++count;
    }
    return count != 0 && (sum % 10) == 0;
}

std::string span_sha256(Rule rule, size_t begin, size_t end) {
    std::string pre(kPlaceholderDomain);
    pre.push_back('\n');
    pre += rule_name(rule);
    pre.push_back(':');
    pre += std::to_string(begin);
    pre.push_back(':');
    pre += std::to_string(end);
    return sha256_hex(pre);
}

std::string placeholder_for(Rule rule, size_t begin, size_t end, Action action) {
    if (action == Action::Allow) {
        return std::string();
    }
    std::string digest = span_sha256(rule, begin, end);
    std::string out;
    if (action == Action::Hash) {
        digest.resize(kHashDigestHex);
        out = "[[HASHED:";
    } else {
        digest.resize(kRedactDigestHex);
        out = "[[REDACTED:";
    }
    out += rule_name(rule);
    out.push_back(':');
    out += digest;
    out += "]]";
    return out;
}

bool Match::operator==(const Match &other) const noexcept {
    return rule == other.rule && begin == other.begin && end == other.end &&
           action == other.action && placeholder == other.placeholder &&
           span_sha256 == other.span_sha256;
}

bool Match::operator!=(const Match &other) const noexcept {
    return !(*this == other);
}

// ===========================================================================
// Configuration
// ===========================================================================

Config default_config() {
    Config config;
    config.rules = {
        {Rule::PrivateKey, Action::Redact, true},
        {Rule::Credential, Action::Redact, true},
        {Rule::ApiKey, Action::Redact, true},
        {Rule::Email, Action::Redact, true},
        {Rule::PaymentCard, Action::Redact, true},
        {Rule::Ssn, Action::Redact, true},
        {Rule::IpAddress, Action::Redact, true},
        {Rule::Phone, Action::Redact, true},
        {Rule::Path, Action::Hash, true},
        {Rule::Username, Action::Redact, true},
    };
    config.path_roots = {"/home/", "/Users/", "/root/", "C:\\Users\\",
                         "C:/Users/"};
    config.username_markers = {"user=", "username=", "user:", "login=", "uid="};
    return config;
}

Status validate_config(const Config &config, std::string *detail) {
    auto fail = [detail](const char *reason) {
        if (detail != nullptr) {
            *detail = reason;
        }
        return Status::RedMalformed;
    };
    bool seen[kRuleCount + 1] = {};
    for (const RuleConfig &rule : config.rules) {
        const size_t index = static_cast<size_t>(rule.rule);
        if (index == 0 || index > kRuleCount) {
            return fail("rule");
        }
        if (seen[index]) {
            return fail("duplicate-rule");
        }
        seen[index] = true;
    }
    const Limits &limits = config.limits;
    if (limits.max_input_bytes == 0 || limits.max_output_bytes == 0 ||
        limits.max_token_bytes == 0 || limits.max_path_bytes == 0 ||
        limits.max_username_bytes == 0 || limits.max_private_key_bytes < 64 ||
        limits.max_matches == 0 || limits.max_matches > 1000000u ||
        limits.max_report_json_bytes < 64 || limits.max_scan_depth == 0 ||
        limits.max_json_depth < 2 || limits.min_generic_token_bytes == 0 ||
        limits.min_entropy_millibits_per_char > 8000 ||
        limits.min_entropy_bits > (1u << 20)) {
        return fail("limits");
    }
    if (detail != nullptr) {
        detail->clear();
    }
    return Status::Ok;
}

// ===========================================================================
// Detection
// ===========================================================================

namespace {

struct Candidate {
    Rule rule;
    size_t begin;
    size_t end;
};

struct ScanState {
    const Config *config = nullptr;
    const Limits *limits = nullptr;
    bool enabled[kRuleCount + 1] = {};
    Action action[kRuleCount + 1] = {};
    std::vector<Candidate> candidates;
    uint32_t suppressed_benign = 0;
    uint32_t rejected_luhn = 0;
    bool overflow = false;
};

size_t rule_index(Rule rule) noexcept { return static_cast<size_t>(rule); }

bool rule_on(const ScanState &state, Rule rule) noexcept {
    return state.enabled[rule_index(rule)];
}

uint32_t rule_priority(Rule rule) noexcept {
    switch (rule) {
    case Rule::PrivateKey:
        return 0;
    case Rule::Credential:
        return 1;
    case Rule::ApiKey:
        return 2;
    case Rule::Email:
        return 3;
    case Rule::PaymentCard:
        return 4;
    case Rule::Ssn:
        return 5;
    case Rule::IpAddress:
        return 6;
    case Rule::Phone:
        return 7;
    case Rule::Path:
        return 8;
    case Rule::Username:
        return 9;
    }
    return 10;
}

void push_candidate(ScanState &state, Rule rule, size_t begin, size_t end) {
    state.candidates.push_back(Candidate{rule, begin, end});
    if (state.candidates.size() > state.limits->max_matches * 4) {
        state.overflow = true;
    }
}

bool all_same_char(std::string_view text) noexcept {
    if (text.size() < 2) {
        return true;
    }
    for (size_t i = 1; i < text.size(); ++i) {
        if (text[i] != text[0]) {
            return false;
        }
    }
    return true;
}

bool is_uuid(std::string_view text) noexcept {
    if (text.size() != 36) {
        return false;
    }
    for (size_t i = 0; i < text.size(); ++i) {
        const bool dash = i == 8 || i == 13 || i == 18 || i == 23;
        if (dash) {
            if (text[i] != '-') {
                return false;
            }
        } else if (!is_hex(text[i])) {
            return false;
        }
    }
    return true;
}

bool is_hex_run(std::string_view text) noexcept {
    if (text.empty()) {
        return false;
    }
    for (char c : text) {
        if (!is_hex(c)) {
            return false;
        }
    }
    const size_t n = text.size();
    return n == 32 || n == 40 || n == 64 || n == 128;
}

// "v1.2", "1.2.3", "4.18.2-beta", but not "1.2.3.4" (that is an IPv4) and not
// a dashed phone number.
bool is_version_like(std::string_view text) noexcept {
    size_t i = 0;
    bool leading_v = false;
    if (i < text.size() && (text[i] == 'v' || text[i] == 'V')) {
        leading_v = true;
        ++i;
    }
    int groups = 0;
    while (i < text.size()) {
        const size_t start = i;
        while (i < text.size() && is_digit(text[i])) {
            ++i;
        }
        if (i == start) {
            break;
        }
        ++groups;
        if (i < text.size() && text[i] == '.') {
            ++i;
            continue;
        }
        break;
    }
    if (groups < 2) {
        return false;
    }
    if (groups <= 3 || leading_v) {
        return true;
    }
    // Four or more numeric groups: only version-ish with a release suffix.
    return i < text.size() && (text[i] == '-' || text[i] == '+' ||
                              is_alpha(text[i]));
}

bool is_date(std::string_view text) noexcept {
    if (text.size() != 10) {
        return false;
    }
    const char sep = text[4];
    if ((sep != '-' && sep != '/') || text[7] != sep) {
        return false;
    }
    for (size_t i = 0; i < 10; ++i) {
        if (i != 4 && i != 7 && !is_digit(text[i])) {
            return false;
        }
    }
    const int year = (text[0] - '0') * 1000 + (text[1] - '0') * 100 +
                     (text[2] - '0') * 10 + (text[3] - '0');
    const int month = (text[5] - '0') * 10 + (text[6] - '0');
    const int day = (text[8] - '0') * 10 + (text[9] - '0');
    return year >= 1900 && year <= 2100 && month >= 1 && month <= 12 &&
           day >= 1 && day <= 31;
}

int digits_value(std::string_view text, size_t begin, size_t len) noexcept {
    int value = 0;
    for (size_t i = 0; i < len; ++i) {
        value = value * 10 + (text[begin + i] - '0');
    }
    return value;
}

// Any three numeric groups with a '-' or '/' separator where one group is a
// plausible 4-digit year and the other two are a plausible month/day pair.
bool is_date_numeric(std::string_view text) noexcept {
    size_t starts[3] = {};
    size_t lens[3] = {};
    int count = 0;
    size_t i = 0;
    while (i < text.size() && count < 3) {
        const size_t start = i;
        while (i < text.size() && is_digit(text[i])) {
            ++i;
        }
        if (i == start) {
            return false;
        }
        starts[count] = start;
        lens[count] = i - start;
        ++count;
        if (i < text.size()) {
            if (text[i] != '-' && text[i] != '/') {
                return false;
            }
            ++i;
        }
    }
    if (count != 3 || i != text.size()) {
        return false;
    }
    int year_index = -1;
    for (int k = 0; k < 3; ++k) {
        if (lens[size_t(k)] == 4) {
            year_index = k;
        }
    }
    if (year_index < 0) {
        return false;
    }
    const int year =
        digits_value(text, starts[size_t(year_index)], lens[size_t(year_index)]);
    if (year < 1900 || year > 2100) {
        return false;
    }
    int small[2] = {};
    int slot = 0;
    for (int k = 0; k < 3; ++k) {
        if (k != year_index) {
            small[slot++] = digits_value(text, starts[size_t(k)], lens[size_t(k)]);
        }
    }
    const bool month_day = (small[0] >= 1 && small[0] <= 12 &&
                            small[1] >= 1 && small[1] <= 31) ||
                           (small[1] >= 1 && small[1] <= 12 && small[0] >= 1 &&
                            small[0] <= 31);
    return month_day;
}

// Four dot-separated short digit groups, e.g. "999.1.1.1": never a phone.
bool is_dotted_quad(std::string_view text) noexcept {
    size_t p = 0;
    int groups = 0;
    while (p < text.size()) {
        const size_t start = p;
        while (p < text.size() && is_digit(text[p]) && p - start < 3) {
            ++p;
        }
        if (p == start) {
            return false;
        }
        ++groups;
        if (p < text.size() && text[p] == '.') {
            ++p;
            continue;
        }
        break;
    }
    return groups == 4 && p == text.size();
}

// Dashed 3-2-4 digit shape: owned by the SSN rule, never re-labelled a phone.
bool is_ssn_shape(std::string_view text) noexcept {
    if (text.size() != 11) {
        return false;
    }
    for (size_t i = 0; i < 11; ++i) {
        if (i == 3 || i == 6) {
            if (text[i] != '-') {
                return false;
            }
        } else if (!is_digit(text[i])) {
            return false;
        }
    }
    return true;
}

struct TokenBounds {
    size_t begin;
    size_t end;
};

TokenBounds expand_token(std::string_view text, size_t begin, size_t end) noexcept {
    auto inside = [](char c) {
        return is_alnum(c) || c == '_' || c == '-' || c == '.' || c == '/' ||
               c == '+' || c == '=' || c == ':';
    };
    while (begin > 0 && inside(text[begin - 1])) {
        --begin;
    }
    while (end < text.size() && inside(text[end])) {
        ++end;
    }
    return TokenBounds{begin, end};
}

bool is_benign_candidate(std::string_view text, size_t begin, size_t end,
                         Rule rule) noexcept {
    const std::string_view raw = text.substr(begin, end - begin);
    if (is_date(raw) || is_date_numeric(raw) || all_same_char(raw)) {
        return true;
    }
    size_t raw_digits = 0;
    for (char c : raw) {
        if (is_digit(c)) {
            ++raw_digits;
        }
    }
    // A phone number with separators has 7+ digits; a semantic version has a
    // handful. Do not let the version control hide a real phone number.
    const bool version_control = !(rule == Rule::Phone && raw_digits >= 7);
    const TokenBounds bounds = expand_token(text, begin, end);
    const std::string_view token =
        text.substr(bounds.begin, bounds.end - bounds.begin);
    if (token.size() > 256) {
        return false;
    }
    if (is_uuid(token) || is_hex_run(token) || is_date(token) ||
        is_date_numeric(token) || all_same_char(token) ||
        (version_control && is_version_like(token))) {
        return true;
    }
    if (rule == Rule::Phone && is_dotted_quad(token)) {
        return true;
    }
    bool all_digits = !token.empty();
    for (char c : token) {
        if (!is_digit(c)) {
            all_digits = false;
            break;
        }
    }
    // A bare 16+ digit number is an id, not a phone (max 15 digits).
    if (all_digits && token.size() >= 16) {
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Detectors. Each returns the exclusive end of the region it consumed (0 when
// it consumed nothing). A non-zero return advances the outer scan, which keeps
// the whole scan linear and prevents re-parsing inside a matched span.
// ---------------------------------------------------------------------------

size_t detect_private_key(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::PrivateKey)) {
        return 0;
    }
    static const char kBegin[] = "-----BEGIN ";
    const size_t begin_len = sizeof(kBegin) - 1;
    if (text.compare(i, begin_len, kBegin) != 0) {
        return 0;
    }
    const size_t n = text.size();
    const size_t cap = std::min(n, i + 128);
    size_t p = i + begin_len;
    while (p < cap && text[p] != '\n' && text[p] != '\r') {
        ++p;
    }
    const std::string_view label = text.substr(i + begin_len, p - (i + begin_len));
    if (label.find("PRIVATE KEY") == std::string_view::npos ||
        label.size() < 5 || label.substr(label.size() - 5) != "-----") {
        return 0;
    }
    const size_t limit = std::min(n, i + state.limits->max_private_key_bytes);
    size_t end = limit;
    bool terminated = false;
    size_t search = p;
    while (search < limit) {
        const size_t q = text.find("-----END ", search);
        if (q == std::string_view::npos || q >= limit) {
            break;
        }
        const size_t e2 = q + 9;
        const size_t cap2 = std::min(n, e2 + 128);
        size_t r = e2;
        while (r < cap2 && text[r] != '\n' && text[r] != '\r') {
            ++r;
        }
        const std::string_view end_label = text.substr(e2, r - e2);
        if (end_label.find("PRIVATE KEY") != std::string_view::npos &&
            end_label.size() >= 5 &&
            end_label.substr(end_label.size() - 5) == "-----") {
            end = r;
            terminated = true;
            break;
        }
        search = q + 9;
    }
    if (!terminated) {
        if (n > limit) {
            // The block is longer than the bound: fail closed, never emit a
            // partially redacted key.
            state.overflow = true;
            return n;
        }
        end = n;
    }
    while (end < n && (text[end] == '\n' || text[end] == '\r')) {
        ++end;
    }
    push_candidate(state, Rule::PrivateKey, i, end);
    return end;
}

size_t detect_userinfo(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::Credential)) {
        return 0;
    }
    if (text.compare(i, 3, "://") != 0) {
        return 0;
    }
    const size_t n = text.size();
    const size_t limit = std::min(n, i + 3 + state.limits->max_token_bytes);
    size_t at = std::string_view::npos;
    size_t colon = std::string_view::npos;
    for (size_t q = i + 3; q < limit; ++q) {
        const char c = text[q];
        if (c == '/') {
            break;
        }
        if (c == '@') {
            at = q;
            break;
        }
        if (c == ':') {
            colon = q;
        }
    }
    if (at == std::string_view::npos || colon == std::string_view::npos ||
        colon >= at) {
        return 0;
    }
    push_candidate(state, Rule::Credential, i + 3, at);
    return at + 1;
}

size_t detect_credential(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::Credential)) {
        return 0;
    }
    if (i > 0 && (is_alnum(text[i - 1]) || text[i - 1] == '_')) {
        return 0;
    }
    static const char *const kKeys[] = {
        "authorization", "client_secret", "refresh_token", "access_token",
        "private_key",   "auth_token",   "password",      "apikey",
        "api_key",       "secret",       "passwd",        "token",
        "pwd",
    };
    const char *matched = nullptr;
    for (const char *key : kKeys) {
        const std::string_view candidate(key);
        if (match_ci(text, i, candidate)) {
            matched = key;
            break;
        }
    }
    if (matched == nullptr) {
        return 0;
    }
    const size_t n = text.size();
    size_t p = i + std::string_view(matched).size();
    while (p < n && (text[p] == ' ' || text[p] == '\t')) {
        ++p;
    }
    if (p < n && text[p] == '"') {
        // key" : value form (JSON-ish)
        ++p;
        while (p < n && (text[p] == ' ' || text[p] == '\t')) {
            ++p;
        }
    }
    if (p >= n || (text[p] != '=' && text[p] != ':')) {
        return 0;
    }
    if (text[p] == '=' && p + 1 < n && text[p + 1] == '=') {
        return 0; // comparison operator, not an assignment
    }
    ++p;
    while (p < n && (text[p] == ' ' || text[p] == '\t')) {
        ++p;
    }
    if (p >= n) {
        return 0;
    }
    const bool authorization = std::string_view(matched) == "authorization";
    if (authorization) {
        size_t s = p;
        while (s < n && is_alpha(text[s])) {
            ++s;
        }
        const std::string_view scheme = text.substr(p, s - p);
        if (scheme_is(scheme, "basic") || scheme_is(scheme, "bearer") ||
            scheme_is(scheme, "token")) {
            size_t q = s;
            while (q < n && text[q] == ' ') {
                ++q;
            }
            size_t e = q;
            while (e < n && is_token_char(text[e])) {
                ++e;
            }
            if (e > q) {
                if (e - q > state.limits->max_token_bytes) {
                    state.overflow = true;
                    return n;
                }
                push_candidate(state, Rule::Credential, q, e);
                return e;
            }
        }
    }
    char quote = 0;
    if (text[p] == '"' || text[p] == '\'') {
        quote = text[p];
        ++p;
    }
    const size_t value_begin = p;
    size_t value_end = p;
    if (quote != 0) {
        while (value_end < n && text[value_end] != quote &&
               text[value_end] != '\n' && text[value_end] != '\r') {
            ++value_end;
        }
    } else {
        while (value_end < n && is_token_char(text[value_end])) {
            ++value_end;
        }
    }
    if (value_end == value_begin) {
        return 0;
    }
    if (value_end - value_begin > state.limits->max_token_bytes) {
        state.overflow = true;
        return n;
    }
    if (value_end - value_begin < 3) {
        return 0;
    }
    push_candidate(state, Rule::Credential, value_begin, value_end);
    return value_end;
}

size_t detect_api_key(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::ApiKey)) {
        return 0;
    }
    if (i > 0 && (is_alnum(text[i - 1]) || text[i - 1] == '_' ||
                  text[i - 1] == '-' || text[i - 1] == '.')) {
        return 0;
    }
    struct PrefixSpec {
        const char *prefix;
        size_t min_payload;
    };
    // Longest prefixes first so "sk_live_" is not shadowed by "sk-".
    static const PrefixSpec kPrefixes[] = {
        {"github_pat_", 20}, {"sk_live_", 16}, {"sk_test_", 16},
        {"pk_live_", 16},    {"rk_live_", 16}, {"glpat-", 20},
        {"xoxb-", 10},       {"xoxp-", 10},    {"xoxa-", 10},
        {"xoxr-", 10},       {"xoxs-", 10},    {"pypi-", 10},
        {"ya29.", 10},       {"hf_", 20},      {"npm_", 16},
        {"AIza", 30},        {"AKIA", 16},     {"ASIA", 16},
        {"ghp_", 20},        {"gho_", 20},     {"ghu_", 20},
        {"ghs_", 20},        {"ghr_", 20},     {"sk-", 16},
        {"eyJ", 10},
    };
    const PrefixSpec *spec = nullptr;
    for (const PrefixSpec &candidate : kPrefixes) {
        const std::string_view prefix(candidate.prefix);
        if (text.compare(i, prefix.size(), prefix) == 0) {
            spec = &candidate;
            break;
        }
    }
    if (spec == nullptr) {
        return 0;
    }
    const size_t n = text.size();
    const size_t prefix_len = std::string_view(spec->prefix).size();
    size_t end = i + prefix_len;
    while (end < n && is_token_char(text[end])) {
        if (end - (i + prefix_len) >= state.limits->max_token_bytes) {
            state.overflow = true;
            return n;
        }
        ++end;
    }
    const std::string_view payload = text.substr(i + prefix_len,
                                                end - (i + prefix_len));
    if (payload.size() < spec->min_payload ||
        payload.size() < state.limits->min_generic_token_bytes) {
        ++state.suppressed_benign;
        return end;
    }
    if (spec->prefix[0] == 'e' && spec->prefix[1] == 'y') { // JWT shape
        size_t dots = 0;
        for (char c : payload) {
            if (c == '.') {
                ++dots;
            }
        }
        if (dots < 2) {
            ++state.suppressed_benign;
            return end;
        }
    }
    const uint64_t millibits = shannon_entropy_millibits(payload);
    if (millibits < uint64_t(state.limits->min_entropy_bits) * 1000u ||
        millibits < uint64_t(state.limits->min_entropy_millibits_per_char) *
                          payload.size()) {
        ++state.suppressed_benign;
        return end;
    }
    push_candidate(state, Rule::ApiKey, i, end);
    return end;
}

size_t detect_email(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::Email)) {
        return 0;
    }
    if (!is_email_local_char(text[i]) ||
        (i > 0 && is_email_local_char(text[i - 1]))) {
        return 0;
    }
    const size_t n = text.size();
    size_t p = i;
    while (p < n && is_email_local_char(text[p])) {
        ++p;
    }
    if (p >= n || text[p] != '@') {
        return 0;
    }
    ++p;
    size_t last_len = 0;
    bool last_alpha = true;
    int labels = 0;
    while (p < n) {
        const size_t start = p;
        while (p < n && (is_alnum(text[p]) || text[p] == '-')) {
            ++p;
        }
        const size_t len = p - start;
        if (len == 0) {
            return 0;
        }
        last_len = len;
        last_alpha = true;
        for (size_t k = start; k < p; ++k) {
            if (!is_alpha(text[k])) {
                last_alpha = false;
                break;
            }
        }
        ++labels;
        if (p < n && text[p] == '.') {
            ++p;
            continue;
        }
        break;
    }
    if (labels < 2 || last_len < 2 || !last_alpha) {
        return 0;
    }
    if (p < n && (is_alnum(text[p]) || text[p] == '-')) {
        return 0;
    }
    push_candidate(state, Rule::Email, i, p);
    return p;
}

size_t detect_card(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::PaymentCard)) {
        return 0;
    }
    if (!is_digit(text[i]) || (i > 0 && is_digit(text[i - 1]))) {
        return 0;
    }
    const size_t n = text.size();
    std::string digits;
    digits.reserve(24);
    size_t p = i;
    size_t end = i;
    while (p < n) {
        const char c = text[p];
        if (is_digit(c)) {
            digits.push_back(c);
            ++p;
            end = p;
            if (digits.size() > 19) {
                return p;
            }
            continue;
        }
        if ((c == ' ' || c == '-') && p + 1 < n && is_digit(text[p + 1])) {
            ++p;
            continue;
        }
        break;
    }
    if (digits.size() < 13) {
        return 0;
    }
    if (!luhn_valid(digits)) {
        ++state.rejected_luhn;
        return end;
    }
    push_candidate(state, Rule::PaymentCard, i, end);
    return end;
}

size_t detect_ssn(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::Ssn)) {
        return 0;
    }
    const size_t n = text.size();
    if (!is_digit(text[i]) || (i > 0 && is_digit(text[i - 1]))) {
        return 0;
    }
    if (i + 11 > n) {
        return 0;
    }
    auto digit = [&](size_t k) { return k < n && is_digit(text[k]); };
    if (!(digit(i) && digit(i + 1) && digit(i + 2) && text[i + 3] == '-' &&
          digit(i + 4) && digit(i + 5) && text[i + 6] == '-' && digit(i + 7) &&
          digit(i + 8) && digit(i + 9) && digit(i + 10))) {
        return 0;
    }
    const size_t end = i + 11;
    if (end < n && (is_digit(text[end]) || text[end] == '-')) {
        return 0;
    }
    const int area = (text[i] - '0') * 100 + (text[i + 1] - '0') * 10 +
                     (text[i + 2] - '0');
    const int group = (text[i + 4] - '0') * 10 + (text[i + 5] - '0');
    const int serial = (text[i + 7] - '0') * 1000 + (text[i + 8] - '0') * 100 +
                       (text[i + 9] - '0') * 10 + (text[i + 10] - '0');
    if (area == 0 || area == 666 || area >= 900 || group == 0 || serial == 0) {
        return 0;
    }
    push_candidate(state, Rule::Ssn, i, end);
    return end;
}

size_t detect_ipv4(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::IpAddress)) {
        return 0;
    }
    if (!is_digit(text[i]) ||
        (i > 0 && (is_digit(text[i - 1]) || text[i - 1] == '.' ||
                   is_alpha(text[i - 1])))) {
        return 0;
    }
    const size_t n = text.size();
    size_t p = i;
    for (int octet = 0; octet < 4; ++octet) {
        const size_t start = p;
        while (p < n && is_digit(text[p]) && p - start < 3) {
            ++p;
        }
        const size_t len = p - start;
        if (len == 0 || len > 3) {
            return 0;
        }
        if (text[start] == '0' && len > 1) {
            return 0;
        }
        int value = 0;
        for (size_t k = start; k < p; ++k) {
            value = value * 10 + (text[k] - '0');
        }
        if (value > 255) {
            return 0;
        }
        if (octet < 3) {
            if (p >= n || text[p] != '.') {
                return 0;
            }
            ++p;
        }
    }
    const size_t end = p;
    if (end < n && (is_digit(text[end]) || text[end] == '.' ||
                    is_alpha(text[end]))) {
        return 0;
    }
    push_candidate(state, Rule::IpAddress, i, end);
    return end;
}

size_t detect_phone(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::Phone)) {
        return 0;
    }
    if (i > 0 && (is_digit(text[i - 1]) || is_alpha(text[i - 1]) ||
                  text[i - 1] == '_' || text[i - 1] == '+')) {
        return 0;
    }
    const char first = text[i];
    if (!(is_digit(first) || first == '+' || first == '(')) {
        return 0;
    }
    const size_t n = text.size();
    size_t p = i;
    bool plus = false;
    bool separator = false;
    bool paren = false;
    size_t digits = 0;
    size_t end = i;
    if (text[p] == '+') {
        plus = true;
        ++p;
    }
    while (p < n) {
        const char c = text[p];
        if (is_digit(c)) {
            ++digits;
            ++p;
            end = p;
            if (digits > 15) {
                break;
            }
            continue;
        }
        if (c == '(' || c == ')') {
            paren = true;
            ++p;
            continue;
        }
        if (c == ' ' || c == '-' || c == '.') {
            size_t q = p;
            bool saw_paren = false;
            while (q < n && (text[q] == ' ' || text[q] == '-' || text[q] == '.' ||
                             text[q] == '(' || text[q] == ')')) {
                if (text[q] == '(' || text[q] == ')') {
                    saw_paren = true;
                }
                ++q;
            }
            if (q < n && is_digit(text[q])) {
                separator = true;
                paren = paren || saw_paren;
                p = q;
                continue;
            }
            break;
        }
        break;
    }
    if (digits < 7 || digits > 15) {
        return 0;
    }
    if (end < n && (is_digit(text[end]) || is_alpha(text[end]) ||
                    text[end] == '_')) {
        return 0;
    }
    if (end < n && text[end] == '.' && end + 1 < n && is_digit(text[end + 1])) {
        return 0;
    }
    if (!plus && !separator && !paren) {
        if (digits < 10 || digits == 9) {
            return 0;
        }
    }
    const std::string_view raw = text.substr(i, end - i);
    if (is_ssn_shape(raw)) {
        ++state.suppressed_benign;
        return end;
    }
    push_candidate(state, Rule::Phone, i, end);
    return end;
}

size_t detect_path(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::Path)) {
        return 0;
    }
    const size_t n = text.size();
    size_t best_end = 0;
    for (const std::string &root : state.config->path_roots) {
        if (root.empty()) {
            continue;
        }
        const std::string_view rootv(root);
        if (text.compare(i, rootv.size(), rootv) != 0) {
            continue;
        }
        size_t p = i + rootv.size();
        while (p < n && is_path_char(text[p]) &&
               p - i < state.limits->max_path_bytes) {
            ++p;
        }
        if (p > best_end) {
            best_end = p;
        }
    }
    if (best_end == 0) {
        return 0;
    }
    if (best_end - i >= state.limits->max_path_bytes && best_end < n &&
        is_path_char(text[best_end])) {
        state.overflow = true;
        return n;
    }
    push_candidate(state, Rule::Path, i, best_end);
    return best_end;
}

size_t detect_username(std::string_view text, size_t i, ScanState &state) {
    if (!rule_on(state, Rule::Username)) {
        return 0;
    }
    if (i > 0 && (is_alnum(text[i - 1]) || text[i - 1] == '_')) {
        return 0;
    }
    const size_t n = text.size();
    for (const std::string &marker : state.config->username_markers) {
        if (marker.empty()) {
            continue;
        }
        const std::string_view markerv(marker);
        if (text.compare(i, markerv.size(), markerv) != 0) {
            continue;
        }
        size_t p = i + markerv.size();
        while (p < n && text[p] == ' ') {
            ++p;
        }
        if (p < n && (text[p] == '"' || text[p] == '\'')) {
            ++p;
        }
        const size_t value_begin = p;
        while (p < n && (is_alnum(text[p]) || text[p] == '.' || text[p] == '_' ||
                         text[p] == '-' || text[p] == '@')) {
            ++p;
        }
        if (p == value_begin) {
            return 0;
        }
        if (p - value_begin > state.limits->max_username_bytes) {
            state.overflow = true;
            return n;
        }
        push_candidate(state, Rule::Username, value_begin, p);
        return p;
    }
    return 0;
}

} // namespace

// ===========================================================================
// Filtering
// ===========================================================================

namespace {

Report base_report(Status status, std::string detail, std::string_view input,
                   ExportPolicy policy) {
    Report report;
    report.status = status;
    report.detail = std::move(detail);
    report.export_policy = policy;
    report.export_allowed = !status_is_red(status);
    report.input_bytes = input.size();
    report.input_sha256 = sha256_hex(input);
    report.output_sha256 = sha256_hex(std::string_view());
    report.receipt_sha256 = compute_report_receipt_sha256(report);
    return report;
}

void finalize_report(Report &report, const std::string &output) {
    report.output_bytes = output.size();
    report.output_sha256 = sha256_hex(output);
    report.receipt_sha256 = compute_report_receipt_sha256(report);
}

} // namespace

Result filter_text(std::string_view input, const Config &config) {
    std::string detail;
    const Status config_status = validate_config(config, &detail);
    if (config_status != Status::Ok) {
        Result result;
        result.status = config_status;
        result.detail = detail;
        result.report = base_report(config_status, detail, input,
                                    ExportPolicy::Internal);
        return result;
    }
    const Limits &limits = config.limits;
    if (input.size() > limits.max_input_bytes) {
        Result result;
        result.status = Status::RedLimit;
        result.detail = "input-bytes";
        result.report = base_report(result.status, result.detail, input,
                                    ExportPolicy::Internal);
        return result;
    }
    if (input.empty()) {
        Result result;
        result.status = Status::NoDataEmpty;
        result.detail = "input";
        result.report = base_report(result.status, result.detail, input,
                                    ExportPolicy::Internal);
        return result;
    }

    ScanState state;
    state.config = &config;
    state.limits = &limits;
    for (const RuleConfig &rule : config.rules) {
        const size_t index = rule_index(rule.rule);
        state.enabled[index] = rule.enabled;
        state.action[index] = rule.action;
    }
    size_t enabled_count = 0;
    for (size_t index = 1; index <= kRuleCount; ++index) {
        if (state.enabled[index]) {
            ++enabled_count;
        }
    }
    if (enabled_count == 0) {
        Result result;
        result.status = Status::NoDataNoRules;
        result.detail = "rules";
        result.report = base_report(result.status, result.detail, input,
                                    ExportPolicy::Internal);
        return result;
    }

    // Depth pass (bracket nesting, fail closed before any detection).
    uint32_t depth = 0;
    uint32_t depth_max = 0;
    for (char c : input) {
        if (c == '(' || c == '[' || c == '{') {
            ++depth;
            if (depth > depth_max) {
                depth_max = depth;
            }
            if (depth > limits.max_scan_depth) {
                Result result;
                result.status = Status::RedDepth;
                result.detail = "depth";
                result.report = base_report(result.status, result.detail, input,
                                            ExportPolicy::Internal);
                return result;
            }
        } else if ((c == ')' || c == ']' || c == '}') && depth > 0) {
            --depth;
        }
    }

    // Detection pass with span skipping.
    size_t i = 0;
    while (i < input.size() && !state.overflow) {
        size_t end = detect_private_key(input, i, state);
        if (end == 0) {
            end = detect_userinfo(input, i, state);
        }
        if (end == 0) {
            end = detect_credential(input, i, state);
        }
        if (end == 0) {
            end = detect_api_key(input, i, state);
        }
        if (end == 0) {
            end = detect_email(input, i, state);
        }
        if (end == 0) {
            end = detect_card(input, i, state);
        }
        if (end == 0) {
            end = detect_ssn(input, i, state);
        }
        if (end == 0) {
            end = detect_ipv4(input, i, state);
        }
        if (end == 0) {
            end = detect_phone(input, i, state);
        }
        if (end == 0) {
            end = detect_path(input, i, state);
        }
        if (end == 0) {
            end = detect_username(input, i, state);
        }
        if (end > i) {
            i = end;
        } else {
            ++i;
        }
    }

    if (state.overflow) {
        Result result;
        result.status = Status::RedLimit;
        result.detail = "candidates";
        result.report = base_report(result.status, result.detail, input,
                                    ExportPolicy::Internal);
        return result;
    }

    // False-positive controls for ambiguous numeric detectors.
    std::vector<Candidate> kept;
    kept.reserve(state.candidates.size());
    for (const Candidate &candidate : state.candidates) {
        if ((candidate.rule == Rule::Phone || candidate.rule == Rule::IpAddress) &&
            is_benign_candidate(input, candidate.begin, candidate.end,
                                candidate.rule)) {
            ++state.suppressed_benign;
            continue;
        }
        kept.push_back(candidate);
    }

    // Overlap resolution: longest span, then rule priority, then earliest.
    std::sort(kept.begin(), kept.end(),
              [](const Candidate &a, const Candidate &b) {
                  const size_t la = a.end - a.begin;
                  const size_t lb = b.end - b.begin;
                  if (la != lb) {
                      return la > lb;
                  }
                  const uint32_t pa = rule_priority(a.rule);
                  const uint32_t pb = rule_priority(b.rule);
                  if (pa != pb) {
                      return pa < pb;
                  }
                  if (a.begin != b.begin) {
                      return a.begin < b.begin;
                  }
                  return a.rule < b.rule;
              });
    std::map<size_t, Candidate> occupied;
    for (const Candidate &candidate : kept) {
        auto it = occupied.lower_bound(candidate.begin);
        bool overlap = false;
        if (it != occupied.end() && it->first < candidate.end) {
            overlap = true;
        }
        if (!overlap && it != occupied.begin()) {
            const auto prev = std::prev(it);
            if (prev->second.end > candidate.begin) {
                overlap = true;
            }
        }
        if (!overlap) {
            occupied.emplace(candidate.begin, candidate);
        }
    }
    if (occupied.size() > limits.max_matches) {
        Result result;
        result.status = Status::RedLimit;
        result.detail = "matches";
        result.report = base_report(result.status, result.detail, input,
                                    ExportPolicy::Internal);
        return result;
    }

    // Substitution.
    std::string output;
    output.reserve(input.size() + occupied.size() * 32);
    std::vector<Match> matches;
    matches.reserve(occupied.size());
    bool denied = false;
    bool output_overflow = false;
    size_t cursor = 0;
    for (const auto &entry : occupied) {
        const Candidate &candidate = entry.second;
        output.append(input.substr(cursor, candidate.begin - cursor));
        Match match;
        match.rule = candidate.rule;
        match.begin = candidate.begin;
        match.end = candidate.end;
        match.action = state.action[rule_index(candidate.rule)];
        match.span_sha256 = span_sha256(candidate.rule, candidate.begin,
                                       candidate.end);
        switch (match.action) {
        case Action::Allow:
            output.append(input.substr(candidate.begin,
                                       candidate.end - candidate.begin));
            break;
        case Action::Redact:
        case Action::Hash:
            match.placeholder = placeholder_for(candidate.rule, candidate.begin,
                                                candidate.end, match.action);
            output += match.placeholder;
            break;
        case Action::Deny:
            match.placeholder = placeholder_for(candidate.rule, candidate.begin,
                                                candidate.end, Action::Redact);
            denied = true;
            break;
        }
        matches.push_back(std::move(match));
        cursor = candidate.end;
        if (output.size() > limits.max_output_bytes) {
            output_overflow = true;
            break;
        }
    }
    if (!output_overflow) {
        output.append(input.substr(cursor));
    }
    if (output_overflow || output.size() > limits.max_output_bytes) {
        Result result;
        result.status = Status::RedLimit;
        result.detail = "output-bytes";
        result.report = base_report(result.status, result.detail, input,
                                    ExportPolicy::Internal);
        return result;
    }

    Report report;
    report.input_bytes = input.size();
    report.input_sha256 = sha256_hex(input);
    report.scan_depth_max = depth_max;
    report.suppressed_benign = state.suppressed_benign;
    report.rejected_luhn = state.rejected_luhn;
    report.matches = std::move(matches);
    report.export_policy = ExportPolicy::Internal;

    if (denied) {
        report.status = Status::RedDenied;
        report.detail = "rule-deny";
        report.export_allowed = false;
        output.clear();
    } else {
        report.status = Status::Ok;
        report.export_allowed = true;
    }
    finalize_report(report, output);

    Result result;
    result.status = report.status;
    result.detail = report.detail;
    result.output = std::move(output);
    result.report = std::move(report);
    return result;
}

Result export_text(std::string_view input, const Config &config,
                   ExportPolicy policy) {
    Result result = filter_text(input, config);
    result.report.export_policy = policy;

    bool deny = false;
    if (policy == ExportPolicy::Quarantine && !input.empty()) {
        deny = true;
    }
    if (policy == ExportPolicy::Public) {
        for (const Match &match : result.report.matches) {
            if (match.action != Action::Redact && match.action != Action::Hash) {
                deny = true;
            }
        }
    }
    if (policy == ExportPolicy::Internal) {
        for (const Match &match : result.report.matches) {
            if (match.action == Action::Deny) {
                deny = true;
            }
        }
    }
    if (deny) {
        if (!status_is_red(result.status)) {
            result.status = Status::RedDenied;
            result.detail = policy == ExportPolicy::Quarantine ? "quarantine"
                                                              : "policy";
            result.report.status = result.status;
            result.report.detail = result.detail;
        }
        result.output.clear();
        result.report.export_allowed = false;
    }
    if (status_is_red(result.status)) {
        result.report.export_allowed = false;
    }
    finalize_report(result.report, result.output);
    return result;
}

// ===========================================================================
// Canonical JSON report
// ===========================================================================

namespace {

void append_json_string(std::string &out, std::string_view text) {
    static const char *const kHex = "0123456789abcdef";
    out.push_back('"');
    for (unsigned char c : text) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        default:
            if (c < 0x20) {
                out += "\\u00";
                out.push_back(kHex[(c >> 4) & 0xfu]);
                out.push_back(kHex[c & 0xfu]);
            } else {
                out.push_back(char(c));
            }
            break;
        }
    }
    out.push_back('"');
}

void field_prefix(std::string &out, bool &first, const char *key) {
    if (!first) {
        out.push_back(',');
    }
    first = false;
    out.push_back('"');
    out += key;
    out += "\":";
}

void field_str(std::string &out, bool &first, const char *key,
               std::string_view value) {
    field_prefix(out, first, key);
    append_json_string(out, value);
}

void field_u64(std::string &out, bool &first, const char *key, uint64_t value) {
    field_prefix(out, first, key);
    out += std::to_string(value);
}

void field_bool(std::string &out, bool &first, const char *key, bool value) {
    field_prefix(out, first, key);
    out += value ? "true" : "false";
}

void append_match(std::string &out, const Match &match) {
    out.push_back('{');
    bool first = true;
    field_str(out, first, "action", action_name(match.action));
    field_u64(out, first, "begin", match.begin);
    field_u64(out, first, "end", match.end);
    field_str(out, first, "placeholder", match.placeholder);
    field_str(out, first, "rule", rule_name(match.rule));
    field_str(out, first, "span_sha256", match.span_sha256);
    out.push_back('}');
}

void append_report_fields(std::string &out, const Report &report,
                          bool with_receipt) {
    bool first = true;
    field_str(out, first, "detail", report.detail);
    field_bool(out, first, "export_allowed", report.export_allowed);
    field_str(out, first, "export_policy",
              export_policy_name(report.export_policy));
    field_u64(out, first, "input_bytes", report.input_bytes);
    field_str(out, first, "input_sha256", report.input_sha256);
    field_prefix(out, first, "matches");
    out.push_back('[');
    for (size_t i = 0; i < report.matches.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        append_match(out, report.matches[i]);
    }
    out.push_back(']');
    field_u64(out, first, "output_bytes", report.output_bytes);
    field_str(out, first, "output_sha256", report.output_sha256);
    if (with_receipt) {
        field_str(out, first, "receipt_sha256", report.receipt_sha256);
    }
    field_u64(out, first, "rejected_luhn", report.rejected_luhn);
    field_u64(out, first, "scan_depth_max", report.scan_depth_max);
    field_str(out, first, "schema", report.schema);
    field_str(out, first, "status", status_token(report.status));
    field_u64(out, first, "suppressed_benign", report.suppressed_benign);
}

} // namespace

std::string canonical_report_body(const Report &report) {
    std::string out;
    out.reserve(512);
    out.push_back('{');
    append_report_fields(out, report, false);
    out.push_back('}');
    return out;
}

std::string report_json(const Report &report) {
    std::string out;
    out.reserve(640);
    out.push_back('{');
    append_report_fields(out, report, true);
    out.push_back('}');
    return out;
}

std::string compute_report_receipt_sha256(const Report &report) {
    return sha256_hex(canonical_report_body(report));
}

// ===========================================================================
// Bounded strict JSON parser (non-negative integers only)
// ===========================================================================

namespace {

struct JsonNode {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    std::string text;
    std::vector<JsonNode> array;
    std::vector<std::pair<std::string, JsonNode>> object;
};

const JsonNode *member(const JsonNode &node, const char *key) noexcept {
    for (const auto &entry : node.object) {
        if (entry.first == key) {
            return &entry.second;
        }
    }
    return nullptr;
}

class JsonParser {
  public:
    JsonParser(std::string_view text, uint32_t max_depth)
        : text_(text), max_depth_(max_depth) {}

    bool parse(JsonNode *out) {
        skip_ws();
        if (!parse_value(out, 1)) {
            return false;
        }
        skip_ws();
        return pos_ == text_.size();
    }

    bool depth_exceeded() const noexcept { return depth_exceeded_; }

  private:
    void skip_ws() noexcept {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonNode *out, uint32_t depth) {
        if (depth > max_depth_) {
            depth_exceeded_ = true;
            return false;
        }
        if (pos_ >= text_.size()) {
            return false;
        }
        const char c = text_[pos_];
        switch (c) {
        case '{':
            return parse_object(out, depth);
        case '[':
            return parse_array(out, depth);
        case '"':
            out->type = JsonNode::Type::String;
            return parse_string(&out->text);
        case 't':
            return literal("true", out, true);
        case 'f':
            return literal("false", out, false);
        case 'n':
            return literal("null", out, false);
        default:
            if (is_digit(c)) {
                return parse_number(out);
            }
            return false;
        }
    }

    bool literal(std::string_view word, JsonNode *out, bool value) {
        if (text_.substr(pos_, word.size()) != word) {
            return false;
        }
        pos_ += word.size();
        out->type = word == "null" ? JsonNode::Type::Null : JsonNode::Type::Bool;
        out->boolean = value;
        return true;
    }

    bool parse_number(JsonNode *out) {
        const size_t start = pos_;
        while (pos_ < text_.size() && is_digit(text_[pos_])) {
            ++pos_;
        }
        if (pos_ == start) {
            return false;
        }
        if (pos_ - start > 1 && text_[start] == '0') {
            return false; // leading zero is not canonical
        }
        out->type = JsonNode::Type::Number;
        out->text = std::string(text_.substr(start, pos_ - start));
        return true;
    }

    bool parse_string(std::string *out) {
        if (pos_ >= text_.size() || text_[pos_] != '"') {
            return false;
        }
        ++pos_;
        out->clear();
        while (pos_ < text_.size()) {
            const unsigned char c = static_cast<unsigned char>(text_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= text_.size()) {
                    return false;
                }
                const char esc = text_[pos_++];
                switch (esc) {
                case '"':
                    out->push_back('"');
                    break;
                case '\\':
                    out->push_back('\\');
                    break;
                case '/':
                    out->push_back('/');
                    break;
                case 'b':
                    out->push_back('\b');
                    break;
                case 'f':
                    out->push_back('\f');
                    break;
                case 'n':
                    out->push_back('\n');
                    break;
                case 'r':
                    out->push_back('\r');
                    break;
                case 't':
                    out->push_back('\t');
                    break;
                case 'u': {
                    if (pos_ + 4 > text_.size()) {
                        return false;
                    }
                    uint32_t code = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int v = hex_value(text_[pos_++]);
                        if (v < 0) {
                            return false;
                        }
                        code = (code << 4) | uint32_t(v);
                    }
                    if (code < 0x80) {
                        out->push_back(char(code));
                    } else {
                        return false; // only ASCII escapes are canonical here
                    }
                    break;
                }
                default:
                    return false;
                }
            } else if (c < 0x20) {
                return false;
            } else {
                out->push_back(char(c));
            }
        }
        return false;
    }

    bool parse_object(JsonNode *out, uint32_t depth) {
        out->type = JsonNode::Type::Object;
        ++pos_; // '{'
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(&key)) {
                return false;
            }
            for (const auto &entry : out->object) {
                if (entry.first == key) {
                    return false; // duplicate key
                }
            }
            skip_ws();
            if (pos_ >= text_.size() || text_[pos_] != ':') {
                return false;
            }
            ++pos_;
            skip_ws();
            JsonNode value;
            if (!parse_value(&value, depth + 1)) {
                return false;
            }
            out->object.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (pos_ >= text_.size()) {
                return false;
            }
            if (text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (text_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return false;
        }
    }

    bool parse_array(JsonNode *out, uint32_t depth) {
        out->type = JsonNode::Type::Array;
        ++pos_; // '['
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            JsonNode value;
            if (!parse_value(&value, depth + 1)) {
                return false;
            }
            out->array.push_back(std::move(value));
            skip_ws();
            if (pos_ >= text_.size()) {
                return false;
            }
            if (text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (text_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return false;
        }
    }

    std::string_view text_;
    size_t pos_ = 0;
    uint32_t max_depth_;
    bool depth_exceeded_ = false;
};

bool exact_keys(const JsonNode &node,
                std::initializer_list<const char *> keys) noexcept {
    if (node.type != JsonNode::Type::Object || node.object.size() != keys.size()) {
        return false;
    }
    for (const char *key : keys) {
        if (member(node, key) == nullptr) {
            return false;
        }
    }
    return true;
}

bool as_bool(const JsonNode *node, bool *out) noexcept {
    if (node == nullptr || node->type != JsonNode::Type::Bool) {
        return false;
    }
    *out = node->boolean;
    return true;
}

bool as_u64(const JsonNode *node, uint64_t *out) noexcept {
    if (node == nullptr || node->type != JsonNode::Type::Number ||
        node->text.empty()) {
        return false;
    }
    uint64_t value = 0;
    for (char c : node->text) {
        const uint64_t digit = uint64_t(c - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            return false;
        }
        value = value * 10u + digit;
    }
    *out = value;
    return true;
}

bool as_str(const JsonNode *node, size_t max_bytes, std::string *out) {
    if (node == nullptr || node->type != JsonNode::Type::String ||
        node->text.size() > max_bytes) {
        return false;
    }
    *out = node->text;
    return true;
}

bool as_sha256(const JsonNode *node, std::string *out) {
    if (!as_str(node, kSha256HexBytes, out) || out->size() != kSha256HexBytes) {
        return false;
    }
    for (char c : *out) {
        if (!is_hex(c)) {
            return false;
        }
    }
    return true;
}

bool status_from_token(std::string_view token, Status *out) noexcept {
    for (const StatusEntry &entry : kStatuses) {
        if (token == entry.token) {
            *out = entry.status;
            return true;
        }
    }
    return false;
}

bool report_from_json(const JsonNode &root, const Limits &limits, Report *report,
                      std::string *detail) {
    auto fail = [detail](const char *reason) {
        if (detail != nullptr) {
            *detail = reason;
        }
        return false;
    };
    if (!exact_keys(root, {"detail", "export_allowed", "export_policy",
                           "input_bytes", "input_sha256", "matches",
                           "output_bytes", "output_sha256", "receipt_sha256",
                           "rejected_luhn", "scan_depth_max", "schema",
                           "status", "suppressed_benign"})) {
        return fail("keys");
    }
    report->schema.clear();
    if (!as_str(member(root, "detail"), 128, &report->detail)) {
        return fail("detail");
    }
    if (!as_bool(member(root, "export_allowed"), &report->export_allowed)) {
        return fail("export_allowed");
    }
    std::string name;
    if (!as_str(member(root, "export_policy"), 32, &name) ||
        !export_policy_from_name(name, &report->export_policy)) {
        return fail("export_policy");
    }
    if (!as_u64(member(root, "input_bytes"), &report->input_bytes)) {
        return fail("input_bytes");
    }
    if (!as_sha256(member(root, "input_sha256"), &report->input_sha256)) {
        return fail("input_sha256");
    }
    if (!as_u64(member(root, "output_bytes"), &report->output_bytes)) {
        return fail("output_bytes");
    }
    if (!as_sha256(member(root, "output_sha256"), &report->output_sha256)) {
        return fail("output_sha256");
    }
    if (!as_sha256(member(root, "receipt_sha256"), &report->receipt_sha256)) {
        return fail("receipt_sha256");
    }
    uint64_t small = 0;
    if (!as_u64(member(root, "rejected_luhn"), &small) ||
        small > std::numeric_limits<uint32_t>::max()) {
        return fail("rejected_luhn");
    }
    report->rejected_luhn = uint32_t(small);
    if (!as_u64(member(root, "scan_depth_max"), &small) ||
        small > std::numeric_limits<uint32_t>::max()) {
        return fail("scan_depth_max");
    }
    report->scan_depth_max = uint32_t(small);
    if (!as_u64(member(root, "suppressed_benign"), &small) ||
        small > std::numeric_limits<uint32_t>::max()) {
        return fail("suppressed_benign");
    }
    report->suppressed_benign = uint32_t(small);
    if (!as_str(member(root, "schema"), 64, &report->schema) ||
        report->schema != kSchemaId) {
        return fail("schema");
    }
    if (!as_str(member(root, "status"), 32, &name) ||
        !status_from_token(name, &report->status)) {
        return fail("status");
    }

    const JsonNode *matches = member(root, "matches");
    if (matches == nullptr || matches->type != JsonNode::Type::Array ||
        matches->array.size() > limits.max_matches) {
        return fail("matches");
    }
    size_t previous_end = 0;
    for (const JsonNode &node : matches->array) {
        if (!exact_keys(node, {"action", "begin", "end", "placeholder", "rule",
                               "span_sha256"})) {
            return fail("match-keys");
        }
        Match match;
        if (!as_str(member(node, "action"), 16, &name) ||
            !action_from_name(name, &match.action)) {
            return fail("match-action");
        }
        if (!as_str(member(node, "rule"), 16, &name) ||
            !rule_from_name(name, &match.rule)) {
            return fail("match-rule");
        }
        uint64_t begin = 0;
        uint64_t end = 0;
        if (!as_u64(member(node, "begin"), &begin) ||
            !as_u64(member(node, "end"), &end) || end <= begin ||
            end > report->input_bytes) {
            return fail("match-span");
        }
        if (begin < previous_end) {
            return fail("match-order");
        }
        previous_end = size_t(end);
        match.begin = size_t(begin);
        match.end = size_t(end);
        if (!as_str(member(node, "placeholder"), 128, &match.placeholder)) {
            return fail("match-placeholder");
        }
        if (!as_sha256(member(node, "span_sha256"), &match.span_sha256)) {
            return fail("match-span-sha256");
        }
        if (match.span_sha256 != span_sha256(match.rule, match.begin, match.end)) {
            return fail("match-span-digest");
        }
        if (match.placeholder !=
            placeholder_for(match.rule, match.begin, match.end, match.action)) {
            return fail("match-placeholder-digest");
        }
        report->matches.push_back(std::move(match));
    }

    if (report->output_bytes > limits.max_output_bytes) {
        return fail("output-bytes");
    }
    if (status_is_red(report->status)) {
        if (report->export_allowed) {
            return fail("export-consistency");
        }
        if (report->output_bytes != 0) {
            return fail("output-consistency");
        }
    }
    if (status_is_nodata(report->status) && !report->matches.empty()) {
        return fail("status-consistency");
    }
    if (report->status == Status::NoDataEmpty && report->input_bytes != 0) {
        return fail("input-consistency");
    }
    if (detail != nullptr) {
        detail->clear();
    }
    return true;
}

} // namespace

Status verify_report_json(std::string_view json, const Limits &limits,
                          std::string *detail) {
    if (detail != nullptr) {
        detail->clear();
    }
    if (json.empty()) {
        if (detail != nullptr) {
            *detail = "absent";
        }
        return Status::NoDataAbsent;
    }
    if (json.size() > limits.max_report_json_bytes) {
        if (detail != nullptr) {
            *detail = "json-bytes";
        }
        return Status::RedLimit;
    }
    JsonParser parser(json, limits.max_json_depth);
    JsonNode root;
    if (!parser.parse(&root)) {
        if (detail != nullptr) {
            *detail = parser.depth_exceeded() ? "json-depth" : "json-syntax";
        }
        return parser.depth_exceeded() ? Status::RedDepth : Status::RedMalformed;
    }
    Report report;
    std::string reason;
    if (!report_from_json(root, limits, &report, &reason)) {
        if (detail != nullptr) {
            *detail = reason;
        }
        return Status::RedSchema;
    }
    if (report_json(report) != json) {
        if (detail != nullptr) {
            *detail = "non-canonical";
        }
        return Status::RedTamper;
    }
    if (compute_report_receipt_sha256(report) != report.receipt_sha256) {
        if (detail != nullptr) {
            *detail = "receipt";
        }
        return Status::RedTamper;
    }
    return Status::Ok;
}

// ===========================================================================
// Matched naive regex control
// ===========================================================================

std::vector<NaiveSpan> naive_regex_scan(std::string_view input) {
    constexpr size_t kNaiveMaxBytes = 64u * 1024u;
    const std::string text(input.substr(0, std::min(input.size(),
                                                   kNaiveMaxBytes)));
    struct Pattern {
        Rule rule;
        const char *expression;
    };
    static const Pattern kPatterns[] = {
        {Rule::Email, "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}"},
        {Rule::IpAddress, "[0-9]{1,3}(\\.[0-9]{1,3}){3}"},
        {Rule::Ssn, "[0-9]{3}-[0-9]{2}-[0-9]{4}"},
        {Rule::PaymentCard, "[0-9][0-9 -]{11,}[0-9]"},
        {Rule::Phone, "\\+?[0-9][0-9 ().-]{6,}[0-9]"},
        {Rule::ApiKey, "[A-Za-z0-9_-]{20,}"},
    };
    std::vector<NaiveSpan> spans;
    for (const Pattern &pattern : kPatterns) {
        const std::regex expression(pattern.expression);
        for (std::cregex_iterator it(text.data(), text.data() + text.size(),
                                    expression);
             it != std::cregex_iterator(); ++it) {
            const std::cmatch &match = *it;
            spans.push_back(NaiveSpan{
                pattern.rule, size_t(match.position()), size_t(match.position() + match.length())});
        }
    }
    std::sort(spans.begin(), spans.end(),
              [](const NaiveSpan &a, const NaiveSpan &b) {
                  if (a.begin != b.begin) {
                      return a.begin < b.begin;
                  }
                  if (a.end != b.end) {
                      return a.end < b.end;
                  }
                  return a.rule < b.rule;
              });
    return spans;
}

} // namespace privacy_filter
} // namespace cyber_llama
