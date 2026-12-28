// Clean-room deterministic model/tensor provenance prototype (R165).
// See include/cyber_llama/model_provenance.hpp for the contract.

#include "cyber_llama/model_provenance.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace model_provenance {

namespace {

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32U - n));
}

bool is_lower_hex_64(const std::string & s) noexcept {
    if (s.size() != 64U) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool is_word_char(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
           (c >= 'a' && c <= 'z') || c == '_';
}

char lower_ascii(char c) noexcept {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c - 'A' + 'a');
    }
    return c;
}

bool find_ci(std::string_view text, std::string_view needle) noexcept {
    if (needle.empty() || needle.size() > text.size()) {
        return false;
    }
    for (size_t i = 0; i + needle.size() <= text.size(); ++i) {
        size_t j = 0;
        for (; j < needle.size(); ++j) {
            if (lower_ascii(text[i + j]) != lower_ascii(needle[j])) {
                break;
            }
        }
        if (j == needle.size()) {
            return true;
        }
    }
    return false;
}

bool starts_with_ci(std::string_view text, size_t pos,
                    std::string_view needle) noexcept {
    if (pos > text.size() || needle.size() > text.size() - pos) {
        return false;
    }
    for (size_t i = 0; i < needle.size(); ++i) {
        if (lower_ascii(text[pos + i]) != lower_ascii(needle[i])) {
            return false;
        }
    }
    return true;
}

bool has_control_chars(const std::string & s, bool allow_newline_tab) noexcept {
    for (unsigned char c : s) {
        if (c == '\n' || c == '\t') {
            if (allow_newline_tab) {
                continue;
            }
            return true;
        }
        if (c < 0x20U || c == 0x7fU) {
            return true;
        }
    }
    return false;
}

bool is_token_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') ||
           (u >= '0' && u <= '9') || c == '_' || c == '-' || c == '.' ||
           c == '+';
}

bool is_identifier_chars(const std::string & s) noexcept {
    if (s.empty()) {
        return false;
    }
    for (char c : s) {
        if (!is_token_char(c)) {
            return false;
        }
    }
    return true;
}

bool valid_path(const std::string & path,
                const ProvenanceLimits & limits) noexcept {
    if (path.empty() || path.size() > limits.max_path_bytes) {
        return false;
    }
    return path.find('\0') == std::string::npos;
}

void set_reason(std::string * reason, ProvenanceStatus status) {
    if (reason != nullptr) {
        *reason = provenance_status_reason(status);
    }
}

std::string json_escape(const std::string & s) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 2U);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20U || c == 0x7fU) {
                    out += "\\u00";
                    out.push_back(hex[(c >> 4U) & 0x0fU]);
                    out.push_back(hex[c & 0x0fU]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string field_or_missing(const std::string & s) {
    return s.empty() ? std::string("NODATA:missing") : s;
}

constexpr uint64_t kMaxFormatBytes = 256ULL;
constexpr uint64_t kMaxJsonDepth = 16ULL;
constexpr uint64_t kMaxJsonNodes = (1ULL << 20);

} // namespace

// ---------------------------------------------------------------------------
// Status / reason names
// ---------------------------------------------------------------------------

const char * provenance_status_name(ProvenanceStatus status) noexcept {
    switch (status) {
        case ProvenanceStatus::Ok:                     return "Ok";
        case ProvenanceStatus::InvalidArgument:        return "InvalidArgument";
        case ProvenanceStatus::FileNotFound:           return "FileNotFound";
        case ProvenanceStatus::IoError:                return "IoError";
        case ProvenanceStatus::LimitExceeded:          return "LimitExceeded";
        case ProvenanceStatus::MalformedManifest:      return "MalformedManifest";
        case ProvenanceStatus::MalformedSegment:       return "MalformedSegment";
        case ProvenanceStatus::SchemaMismatch:         return "SchemaMismatch";
        case ProvenanceStatus::SecretMaterial:         return "SecretMaterial";
        case ProvenanceStatus::SegmentBounds:          return "SegmentBounds";
        case ProvenanceStatus::SegmentOverlap:         return "SegmentOverlap";
        case ProvenanceStatus::SegmentHashInvalid:     return "SegmentHashInvalid";
        case ProvenanceStatus::EmptySegments:          return "EmptySegments";
        case ProvenanceStatus::MerkleMismatch:         return "MerkleMismatch";
        case ProvenanceStatus::ManifestDigestMismatch: return "ManifestDigestMismatch";
        case ProvenanceStatus::ChangedSegment:         return "ChangedSegment";
        case ProvenanceStatus::TruncatedFile:          return "TruncatedFile";
        case ProvenanceStatus::ReorderedSegment:       return "ReorderedSegment";
        case ProvenanceStatus::DuplicateSegment:       return "DuplicateSegment";
        case ProvenanceStatus::MissingSegment:         return "MissingSegment";
        case ProvenanceStatus::UnexpectedSegment:      return "UnexpectedSegment";
        case ProvenanceStatus::FileSizeMismatch:       return "FileSizeMismatch";
        case ProvenanceStatus::DuplicateManifest:      return "DuplicateManifest";
        case ProvenanceStatus::CacheMiss:              return "CacheMiss";
    }
    return "InvalidArgument";
}

const char * provenance_status_reason(ProvenanceStatus status) noexcept {
    switch (status) {
        case ProvenanceStatus::Ok:                     return "OK";
        case ProvenanceStatus::InvalidArgument:        return "RED:invalid-argument";
        case ProvenanceStatus::FileNotFound:           return "NODATA:file-not-found";
        case ProvenanceStatus::IoError:                return "NODATA:io-error";
        case ProvenanceStatus::LimitExceeded:          return "RED:limit-exceeded";
        case ProvenanceStatus::MalformedManifest:      return "RED:malformed-manifest";
        case ProvenanceStatus::MalformedSegment:       return "RED:malformed-segment";
        case ProvenanceStatus::SchemaMismatch:         return "RED:schema-mismatch";
        case ProvenanceStatus::SecretMaterial:         return "RED:secret-material";
        case ProvenanceStatus::SegmentBounds:          return "RED:segment-bounds";
        case ProvenanceStatus::SegmentOverlap:         return "RED:segment-overlap";
        case ProvenanceStatus::SegmentHashInvalid:     return "RED:segment-hash-invalid";
        case ProvenanceStatus::EmptySegments:          return "RED:empty-segments";
        case ProvenanceStatus::MerkleMismatch:         return "RED:merkle-mismatch";
        case ProvenanceStatus::ManifestDigestMismatch: return "RED:manifest-digest-mismatch";
        case ProvenanceStatus::ChangedSegment:         return "RED:changed-segment";
        case ProvenanceStatus::TruncatedFile:          return "RED:truncated-file";
        case ProvenanceStatus::ReorderedSegment:       return "RED:reordered-segment";
        case ProvenanceStatus::DuplicateSegment:       return "RED:duplicate-segment";
        case ProvenanceStatus::MissingSegment:         return "RED:missing-segment";
        case ProvenanceStatus::UnexpectedSegment:      return "RED:unexpected-segment";
        case ProvenanceStatus::FileSizeMismatch:       return "RED:file-size-mismatch";
        case ProvenanceStatus::DuplicateManifest:      return "RED:duplicate-manifest";
        case ProvenanceStatus::CacheMiss:              return "NODATA:cache-miss";
    }
    return "RED:invalid-argument";
}

bool provenance_status_ok(ProvenanceStatus status) noexcept {
    return status == ProvenanceStatus::Ok;
}

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

bool validate_limits(const ProvenanceLimits & limits,
                     std::string * reason) noexcept {
    const bool ok =
            limits.hash_chunk_bytes > 0U &&
            limits.hash_chunk_bytes <= kHardMaxHashChunkBytes &&
            limits.max_file_bytes > 0ULL &&
            limits.max_file_bytes <= kHardMaxFileBytes &&
            limits.max_segments > 0ULL &&
            limits.max_segments <= kHardMaxSegments &&
            limits.max_path_bytes > 0ULL &&
            limits.max_path_bytes <= kHardMaxPathBytes &&
            limits.max_name_bytes > 0ULL &&
            limits.max_name_bytes <= kHardMaxNameBytes &&
            limits.max_field_bytes > 0ULL &&
            limits.max_field_bytes <= kHardMaxFieldBytes &&
            limits.max_notes_bytes > 0ULL &&
            limits.max_notes_bytes <= kHardMaxNotesBytes &&
            limits.max_dtype_bytes > 0ULL &&
            limits.max_dtype_bytes <= kHardMaxNameBytes &&
            limits.max_quant_bytes > 0ULL &&
            limits.max_quant_bytes <= kHardMaxNameBytes &&
            limits.max_json_bytes > 0ULL &&
            limits.max_json_bytes <= kHardMaxJsonBytes &&
            limits.max_cache_entries > 0ULL &&
            limits.max_cache_entries <= kHardMaxCacheEntries;
    if (!ok) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

namespace {

const uint32_t kSha256K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

uint32_t load_be32(const uint8_t * p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24U) |
           (static_cast<uint32_t>(p[1]) << 16U) |
           (static_cast<uint32_t>(p[2]) << 8U) |
           static_cast<uint32_t>(p[3]);
}

std::string hex_from_state(const uint32_t state[8]) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64U);
    for (size_t i = 0; i < 8U; ++i) {
        for (size_t j = 0; j < 4U; ++j) {
            const uint8_t byte = static_cast<uint8_t>(
                    (state[i] >> (24U - 8U * j)) & 0xffU);
            out[2U * (4U * i + j)] = hex[(byte >> 4U) & 0x0fU];
            out[2U * (4U * i + j) + 1U] = hex[byte & 0x0fU];
        }
    }
    return out;
}

} // namespace

StreamingSha256::StreamingSha256() noexcept {
    reset();
}

void StreamingSha256::reset() noexcept {
    state_[0] = 0x6a09e667U;
    state_[1] = 0xbb67ae85U;
    state_[2] = 0x3c6ef372U;
    state_[3] = 0xa54ff53aU;
    state_[4] = 0x510e527fU;
    state_[5] = 0x9b05688cU;
    state_[6] = 0x1f83d9abU;
    state_[7] = 0x5be0cd19U;
    total_bytes_ = 0ULL;
    buffer_len_ = 0U;
    finalized_ = false;
    digest_hex_.clear();
    std::memset(buffer_, 0, sizeof(buffer_));
}

void StreamingSha256::transform(const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (size_t i = 0; i < 16U; ++i) {
        w[i] = load_be32(block + 4U * i);
    }
    for (size_t i = 16U; i < 64U; ++i) {
        const uint32_t s0 = rotr32(w[i - 15U], 7U) ^
                            rotr32(w[i - 15U], 18U) ^
                            (w[i - 15U] >> 3U);
        const uint32_t s1 = rotr32(w[i - 2U], 17U) ^
                            rotr32(w[i - 2U], 19U) ^
                            (w[i - 2U] >> 10U);
        w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (size_t i = 0; i < 64U; ++i) {
        const uint32_t s1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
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

void StreamingSha256::update(const void * data, size_t len) noexcept {
    if (finalized_ || data == nullptr || len == 0U) {
        return;
    }
    const uint8_t * p = static_cast<const uint8_t *>(data);
    total_bytes_ += static_cast<uint64_t>(len);

    if (buffer_len_ != 0U) {
        const size_t need = 64U - buffer_len_;
        const size_t take = len < need ? len : need;
        std::memcpy(buffer_ + buffer_len_, p, take);
        buffer_len_ += take;
        p += take;
        len -= take;
        if (buffer_len_ == 64U) {
            transform(buffer_);
            buffer_len_ = 0U;
        }
    }

    while (len >= 64U) {
        transform(p);
        p += 64U;
        len -= 64U;
    }

    if (len != 0U) {
        std::memcpy(buffer_, p, len);
        buffer_len_ = len;
    }
}

void StreamingSha256::update(std::string_view chunk) noexcept {
    if (!chunk.empty()) {
        update(chunk.data(), chunk.size());
    }
}

std::string StreamingSha256::final_hex() {
    if (!finalized_) {
        const uint64_t bit_len = total_bytes_ * 8ULL;
        buffer_[buffer_len_++] = 0x80U;
        if (buffer_len_ > 56U) {
            while (buffer_len_ < 64U) {
                buffer_[buffer_len_++] = 0U;
            }
            transform(buffer_);
            buffer_len_ = 0U;
        }
        while (buffer_len_ < 56U) {
            buffer_[buffer_len_++] = 0U;
        }
        for (size_t i = 0; i < 8U; ++i) {
            buffer_[56U + i] = static_cast<uint8_t>(
                    (bit_len >> (56U - 8U * i)) & 0xffU);
        }
        transform(buffer_);
        digest_hex_ = hex_from_state(state_);
        finalized_ = true;
    }
    return digest_hex_;
}

uint64_t StreamingSha256::bytes_updated() const noexcept {
    return total_bytes_;
}

std::string sha256_hex(const void * data, size_t len) {
    StreamingSha256 h;
    if (data != nullptr && len != 0U) {
        h.update(data, len);
    }
    return h.final_hex();
}

std::string sha256_hex(std::string_view data) {
    return sha256_hex(data.data(), data.size());
}

// ---------------------------------------------------------------------------
// Secret material screen
// ---------------------------------------------------------------------------

namespace {

enum class CharSet : uint8_t {
    Alnum = 0,
    AlnumUnderscore = 1,
    AlnumUnderscoreDash = 2,
    UpperDigit = 3,
};

bool char_in_set(char c, CharSet set) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    const bool alpha = (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z');
    const bool digit = (u >= '0' && u <= '9');
    const bool upper = (u >= 'A' && u <= 'Z');
    switch (set) {
        case CharSet::Alnum:
            return alpha || digit;
        case CharSet::AlnumUnderscore:
            return alpha || digit || c == '_';
        case CharSet::AlnumUnderscoreDash:
            return alpha || digit || c == '_' || c == '-';
        case CharSet::UpperDigit:
            return upper || digit;
    }
    return false;
}

bool token_rule_matches(std::string_view text, size_t pos,
                        const char * prefix, size_t min_len,
                        CharSet set) noexcept {
    const std::string_view p(prefix);
    if (p.size() > text.size() - pos ||
        text.compare(pos, p.size(), p) != 0) {
        return false;
    }
    if (pos > 0U && is_word_char(text[pos - 1U])) {
        return false;
    }
    size_t n = pos + p.size();
    size_t count = 0;
    while (n < text.size() && char_in_set(text[n], set)) {
        ++count;
        ++n;
    }
    return count >= min_len;
}

bool scan_assignment(std::string_view text, size_t pos,
                     std::string_view key) noexcept {
    if (pos > 0U && is_word_char(text[pos - 1U])) {
        return false;
    }
    if (!starts_with_ci(text, pos, key)) {
        return false;
    }
    size_t p = pos + key.size();
    if (p < text.size() && is_word_char(text[p])) {
        return false;
    }
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) {
        ++p;
    }
    if (p < text.size() && (text[p] == '"' || text[p] == '\'')) {
        ++p;
    }
    if (p >= text.size() || (text[p] != '=' && text[p] != ':')) {
        return false;
    }
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) {
        ++p;
    }
    if (p < text.size() && (text[p] == '"' || text[p] == '\'')) {
        ++p;
    }
    size_t value_len = 0;
    while (p < text.size()) {
        const char c = text[p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ',' ||
            c == ';' || c == '"' || c == '\'') {
            break;
        }
        ++value_len;
        ++p;
    }
    return value_len >= 4U;
}

} // namespace

bool contains_secret_material(std::string_view text) noexcept {
    if (text.empty()) {
        return false;
    }

    // PEM private-key envelopes.
    if (find_ci(text, "PRIVATE KEY-----") &&
        find_ci(text, "-----BEGIN")) {
        return true;
    }

    // Well-known credential prefixes at word boundaries.
    static const struct {
        const char * prefix;
        size_t       min_len;
        CharSet      set;
    } kRules[] = {
        {"sk-",        16U, CharSet::AlnumUnderscoreDash},
        {"sk_live_",   16U, CharSet::AlnumUnderscore},
        {"sk_test_",   16U, CharSet::AlnumUnderscore},
        {"ghp_",       20U, CharSet::Alnum},
        {"gho_",       20U, CharSet::Alnum},
        {"ghu_",       20U, CharSet::Alnum},
        {"ghs_",       20U, CharSet::Alnum},
        {"ghr_",       20U, CharSet::Alnum},
        {"github_pat_", 20U, CharSet::AlnumUnderscore},
        {"xoxb-",      10U, CharSet::AlnumUnderscoreDash},
        {"xoxp-",      10U, CharSet::AlnumUnderscoreDash},
        {"xoxa-",      10U, CharSet::AlnumUnderscoreDash},
        {"xoxr-",      10U, CharSet::AlnumUnderscoreDash},
        {"xoxs-",      10U, CharSet::AlnumUnderscoreDash},
        {"hf_",        20U, CharSet::Alnum},
        {"AKIA",       16U, CharSet::UpperDigit},
        {"AIza",       30U, CharSet::AlnumUnderscoreDash},
        {"glpat-",     20U, CharSet::AlnumUnderscoreDash},
        {"npm_",       20U, CharSet::Alnum},
    };
    for (size_t i = 0; i < text.size(); ++i) {
        for (const auto & rule : kRules) {
            if (token_rule_matches(text, i, rule.prefix, rule.min_len,
                                   rule.set)) {
                return true;
            }
        }
    }

    // Authorization bearer token.
    for (size_t i = 0; i < text.size(); ++i) {
        if (!starts_with_ci(text, i, "bearer")) {
            continue;
        }
        if (i > 0U && is_word_char(text[i - 1U])) {
            continue;
        }
        size_t p = i + 6U;
        if (p >= text.size() || (text[p] != ' ' && text[p] != '\t')) {
            continue;
        }
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) {
            ++p;
        }
        size_t n = 0;
        while (p < text.size()) {
            const char c = text[p];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                c == '"' || c == '\'') {
                break;
            }
            ++n;
            ++p;
        }
        if (n >= 8U) {
            return true;
        }
    }

    // key = value / key: value assignments for credential-like keys.
    static const char * const kKeys[] = {
        "password", "passwd", "secret", "api_key", "apikey",
        "access_token", "auth_token", "client_secret", "private_key",
        "token",
    };
    for (size_t i = 0; i < text.size(); ++i) {
        for (const char * key : kKeys) {
            if (scan_assignment(text, i, std::string_view(key))) {
                return true;
            }
        }
    }

    // URL userinfo with an embedded password (scheme://user:pass@host).
    for (size_t i = 0; i + 3U <= text.size(); ++i) {
        if (text[i] != ':' || text[i + 1U] != '/' || text[i + 2U] != '/') {
            continue;
        }
        size_t p = i + 3U;
        bool saw_colon = false;
        size_t pass_chars = 0;
        for (; p < text.size(); ++p) {
            const char c = text[p];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                c == '/' || c == '?' || c == '#') {
                break;
            }
            if (c == '@') {
                if (saw_colon && pass_chars > 0U) {
                    return true;
                }
                break;
            }
            if (c == ':') {
                saw_colon = true;
                pass_chars = 0;
            } else if (saw_colon) {
                ++pass_chars;
            }
        }
    }

    return false;
}

// ---------------------------------------------------------------------------
// Files / hashing
// ---------------------------------------------------------------------------

namespace {

ProvenanceStatus open_for_read(const std::string & path, std::FILE ** out) {
    if (out == nullptr) {
        return ProvenanceStatus::InvalidArgument;
    }
    *out = nullptr;
    errno = 0;
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        if (errno == ENOENT || errno == ENOTDIR) {
            return ProvenanceStatus::FileNotFound;
        }
        return ProvenanceStatus::IoError;
    }
    *out = f;
    return ProvenanceStatus::Ok;
}

ProvenanceStatus file_size_from_stream(std::FILE * f,
                                       const ProvenanceLimits & limits,
                                       uint64_t * out_size) {
    if (std::fseek(f, 0, SEEK_END) != 0) {
        return ProvenanceStatus::IoError;
    }
    const long pos = std::ftell(f);
    if (pos < 0) {
        return ProvenanceStatus::IoError;
    }
    const uint64_t size = static_cast<uint64_t>(pos);
    if (size > limits.max_file_bytes) {
        return ProvenanceStatus::LimitExceeded;
    }
    if (out_size != nullptr) {
        *out_size = size;
    }
    return ProvenanceStatus::Ok;
}

void reset_hash_result(HashResult * out, ProvenanceStatus status) {
    if (out == nullptr) {
        return;
    }
    *out = HashResult{};
    out->status = status;
    out->reason = provenance_status_reason(status);
}

} // namespace

ProvenanceStatus probe_file_size(const std::string & path,
                                 const ProvenanceLimits & limits,
                                 uint64_t * out_size,
                                 std::string * reason) {
    if (!validate_limits(limits, reason)) {
        return ProvenanceStatus::InvalidArgument;
    }
    if (out_size == nullptr || !valid_path(path, limits)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    std::FILE * f = nullptr;
    ProvenanceStatus st = open_for_read(path, &f);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }
    uint64_t size = 0;
    st = file_size_from_stream(f, limits, &size);
    std::fclose(f);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }
    *out_size = size;
    set_reason(reason, ProvenanceStatus::Ok);
    return ProvenanceStatus::Ok;
}

ProvenanceStatus hash_file(const std::string & path,
                           const ProvenanceLimits & limits,
                           HashResult * out) {
    if (out == nullptr) {
        return ProvenanceStatus::InvalidArgument;
    }
    reset_hash_result(out, ProvenanceStatus::InvalidArgument);
    if (!validate_limits(limits)) {
        return out->status;
    }
    if (!valid_path(path, limits)) {
        return out->status;
    }

    std::FILE * f = nullptr;
    ProvenanceStatus st = open_for_read(path, &f);
    if (st != ProvenanceStatus::Ok) {
        reset_hash_result(out, st);
        return st;
    }

    uint64_t probed_size = 0;
    st = file_size_from_stream(f, limits, &probed_size);
    if (st != ProvenanceStatus::Ok) {
        std::fclose(f);
        reset_hash_result(out, st);
        return st;
    }
    if (std::fseek(f, 0, SEEK_SET) != 0) {
        std::fclose(f);
        reset_hash_result(out, ProvenanceStatus::IoError);
        return out->status;
    }

    std::vector<uint8_t> buf(limits.hash_chunk_bytes);
    StreamingSha256 hasher;
    uint64_t total = 0ULL;
    uint64_t chunks = 0ULL;

    for (;;) {
        const size_t n = std::fread(buf.data(), 1U, buf.size(), f);
        if (n != 0U) {
            if (static_cast<uint64_t>(n) > limits.max_file_bytes - total) {
                std::fclose(f);
                reset_hash_result(out, ProvenanceStatus::LimitExceeded);
                return out->status;
            }
            hasher.update(buf.data(), n);
            total += static_cast<uint64_t>(n);
            ++chunks;
        }
        if (n < buf.size()) {
            if (std::ferror(f) != 0) {
                std::fclose(f);
                reset_hash_result(out, ProvenanceStatus::IoError);
                return out->status;
            }
            break;
        }
    }
    std::fclose(f);

    out->status = ProvenanceStatus::Ok;
    out->reason = provenance_status_reason(ProvenanceStatus::Ok);
    out->sha256 = hasher.final_hex();
    out->bytes_hashed = total;
    out->chunks_read = chunks;
    return out->status;
}

ProvenanceStatus hash_file_segment(const std::string & path,
                                   uint64_t offset,
                                   uint64_t length,
                                   const ProvenanceLimits & limits,
                                   HashResult * out) {
    if (out == nullptr) {
        return ProvenanceStatus::InvalidArgument;
    }
    reset_hash_result(out, ProvenanceStatus::InvalidArgument);
    if (!validate_limits(limits)) {
        return out->status;
    }
    if (!valid_path(path, limits)) {
        return out->status;
    }
    if (length > UINT64_MAX - offset) {
        reset_hash_result(out, ProvenanceStatus::SegmentBounds);
        return out->status;
    }

    std::FILE * f = nullptr;
    ProvenanceStatus st = open_for_read(path, &f);
    if (st != ProvenanceStatus::Ok) {
        reset_hash_result(out, st);
        return st;
    }

    uint64_t size = 0;
    st = file_size_from_stream(f, limits, &size);
    if (st != ProvenanceStatus::Ok) {
        std::fclose(f);
        reset_hash_result(out, st);
        return st;
    }
    if (offset > size || length > size - offset) {
        std::fclose(f);
        reset_hash_result(out, ProvenanceStatus::TruncatedFile);
        return out->status;
    }
    if (offset > static_cast<uint64_t>(LONG_MAX)) {
        std::fclose(f);
        reset_hash_result(out, ProvenanceStatus::LimitExceeded);
        return out->status;
    }
    if (std::fseek(f, static_cast<long>(offset), SEEK_SET) != 0) {
        std::fclose(f);
        reset_hash_result(out, ProvenanceStatus::IoError);
        return out->status;
    }

    std::vector<uint8_t> buf(limits.hash_chunk_bytes);
    StreamingSha256 hasher;
    uint64_t remaining = length;
    uint64_t chunks = 0ULL;

    while (remaining > 0ULL) {
        const size_t want = static_cast<size_t>(
                remaining < static_cast<uint64_t>(buf.size())
                        ? remaining
                        : static_cast<uint64_t>(buf.size()));
        const size_t n = std::fread(buf.data(), 1U, want, f);
        if (n == 0U) {
            const bool io = std::ferror(f) != 0;
            std::fclose(f);
            reset_hash_result(out, io ? ProvenanceStatus::IoError
                                      : ProvenanceStatus::TruncatedFile);
            return out->status;
        }
        hasher.update(buf.data(), n);
        ++chunks;
        remaining -= static_cast<uint64_t>(n);
        if (n < want) {
            const bool io = std::ferror(f) != 0;
            std::fclose(f);
            reset_hash_result(out, io ? ProvenanceStatus::IoError
                                      : ProvenanceStatus::TruncatedFile);
            return out->status;
        }
    }
    std::fclose(f);

    out->status = ProvenanceStatus::Ok;
    out->reason = provenance_status_reason(ProvenanceStatus::Ok);
    out->sha256 = hasher.final_hex();
    out->bytes_hashed = length;
    out->chunks_read = chunks;
    return out->status;
}

// ---------------------------------------------------------------------------
// Merkle tree
// ---------------------------------------------------------------------------

namespace {

constexpr const char * kLeafDomain =
        "cyber-llama.model-provenance.leaf.v1";
constexpr const char * kNodeDomain =
        "cyber-llama.model-provenance.node.v1";
constexpr const char * kEmptyDomain =
        "cyber-llama.model-provenance.merkle.empty.v1";

} // namespace

std::string merkle_leaf_hash(const SegmentDescriptor & segment, uint32_t index) {
    std::string buf;
    buf.reserve(256U + segment.name.size() + segment.dtype.size() +
                segment.quant.size());
    buf += kLeafDomain;
    buf.push_back('\n');
    buf += std::to_string(index);
    buf.push_back('\n');
    buf += segment.name;
    buf.push_back('\n');
    buf += std::to_string(segment.offset);
    buf.push_back('\n');
    buf += std::to_string(segment.length);
    buf.push_back('\n');
    buf += segment.dtype;
    buf.push_back('\n');
    buf += field_or_missing(segment.quant);
    buf.push_back('\n');
    buf += segment.sha256;
    return sha256_hex(buf);
}

ProvenanceStatus merkle_root_from_leaf_hashes(
        const std::vector<std::string> & leaf_hashes,
        std::string * out_root,
        std::string * reason) {
    if (out_root == nullptr) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    for (const std::string & leaf : leaf_hashes) {
        if (!is_lower_hex_64(leaf)) {
            set_reason(reason, ProvenanceStatus::SegmentHashInvalid);
            return ProvenanceStatus::SegmentHashInvalid;
        }
    }
    if (leaf_hashes.empty()) {
        *out_root = sha256_hex(std::string_view(kEmptyDomain));
        set_reason(reason, ProvenanceStatus::Ok);
        return ProvenanceStatus::Ok;
    }

    std::vector<std::string> level = leaf_hashes;
    std::sort(level.begin(), level.end());
    while (level.size() > 1U) {
        std::vector<std::string> next;
        next.reserve((level.size() + 1U) / 2U);
        for (size_t i = 0; i < level.size(); i += 2U) {
            if (i + 1U < level.size()) {
                std::string node;
                node.reserve(128U + 2U * (sizeof(kNodeDomain) - 1U));
                node += kNodeDomain;
                node.push_back('\n');
                node += level[i];
                node.push_back('\n');
                node += level[i + 1U];
                next.push_back(sha256_hex(node));
            } else {
                next.push_back(level[i]);
            }
        }
        level.swap(next);
    }
    *out_root = level[0];
    set_reason(reason, ProvenanceStatus::Ok);
    return ProvenanceStatus::Ok;
}

std::string manifest_merkle_root(
        const std::vector<SegmentDescriptor> & segments) {
    std::vector<std::string> leaves;
    leaves.reserve(segments.size());
    for (size_t i = 0; i < segments.size(); ++i) {
        leaves.push_back(merkle_leaf_hash(segments[i],
                                          static_cast<uint32_t>(i)));
    }
    std::string root;
    (void) merkle_root_from_leaf_hashes(leaves, &root, nullptr);
    return root;
}

// ---------------------------------------------------------------------------
// Manifest validation / building
// ---------------------------------------------------------------------------

namespace {

ProvenanceStatus validate_manifest_text_fields(const ModelManifest & m,
                                               const ProvenanceLimits & limits) {
    if (m.model_name.empty() ||
        m.model_name.size() > limits.max_name_bytes ||
        has_control_chars(m.model_name, false)) {
        return m.model_name.size() > limits.max_name_bytes
                ? ProvenanceStatus::LimitExceeded
                : ProvenanceStatus::MalformedManifest;
    }
    if (contains_secret_material(m.model_name)) {
        return ProvenanceStatus::SecretMaterial;
    }

    if (m.format.empty() || m.format.size() > kMaxFormatBytes ||
        !is_identifier_chars(m.format)) {
        return m.format.size() > kMaxFormatBytes
                ? ProvenanceStatus::LimitExceeded
                : ProvenanceStatus::MalformedManifest;
    }
    if (contains_secret_material(m.format)) {
        return ProvenanceStatus::SecretMaterial;
    }

    const std::string * simple_fields[3] = {
            &m.source, &m.license, &m.rights
    };
    for (const std::string * field : simple_fields) {
        if (field->size() > limits.max_field_bytes) {
            return ProvenanceStatus::LimitExceeded;
        }
        if (!field->empty()) {
            if (has_control_chars(*field, false)) {
                return ProvenanceStatus::MalformedManifest;
            }
            if (contains_secret_material(*field)) {
                return ProvenanceStatus::SecretMaterial;
            }
        }
    }
    if (m.notes.size() > limits.max_notes_bytes) {
        return ProvenanceStatus::LimitExceeded;
    }
    if (!m.notes.empty()) {
        if (has_control_chars(m.notes, true)) {
            return ProvenanceStatus::MalformedManifest;
        }
        if (contains_secret_material(m.notes)) {
            return ProvenanceStatus::SecretMaterial;
        }
    }
    return ProvenanceStatus::Ok;
}

ProvenanceStatus validate_segments(
        const std::vector<SegmentDescriptor> & segments,
        const ProvenanceLimits & limits,
        uint64_t file_size,
        bool require_hash) {
    if (segments.empty()) {
        return ProvenanceStatus::EmptySegments;
    }
    if (static_cast<uint64_t>(segments.size()) > limits.max_segments) {
        return ProvenanceStatus::LimitExceeded;
    }

    std::map<std::string, size_t> seen_names;
    uint64_t prev_end = 0ULL;
    for (size_t i = 0; i < segments.size(); ++i) {
        const SegmentDescriptor & seg = segments[i];
        if (seg.name.empty() || seg.name.size() > limits.max_name_bytes) {
            return seg.name.size() > limits.max_name_bytes
                    ? ProvenanceStatus::LimitExceeded
                    : ProvenanceStatus::MalformedSegment;
        }
        if (has_control_chars(seg.name, false)) {
            return ProvenanceStatus::MalformedSegment;
        }
        if (contains_secret_material(seg.name)) {
            return ProvenanceStatus::SecretMaterial;
        }
        if (!seen_names.emplace(seg.name, i).second) {
            return ProvenanceStatus::DuplicateSegment;
        }

        if (seg.dtype.empty() || seg.dtype.size() > limits.max_dtype_bytes ||
            !is_identifier_chars(seg.dtype)) {
            return seg.dtype.size() > limits.max_dtype_bytes
                    ? ProvenanceStatus::LimitExceeded
                    : ProvenanceStatus::MalformedSegment;
        }
        if (contains_secret_material(seg.dtype)) {
            return ProvenanceStatus::SecretMaterial;
        }
        if (seg.quant.size() > limits.max_quant_bytes) {
            return ProvenanceStatus::LimitExceeded;
        }
        if (!seg.quant.empty() &&
            (!is_identifier_chars(seg.quant) ||
             has_control_chars(seg.quant, false))) {
            return ProvenanceStatus::MalformedSegment;
        }
        if (!seg.quant.empty() && contains_secret_material(seg.quant)) {
            return ProvenanceStatus::SecretMaterial;
        }
        if (require_hash && !is_lower_hex_64(seg.sha256)) {
            return ProvenanceStatus::SegmentHashInvalid;
        }

        if (seg.length == 0ULL ||
            seg.length > UINT64_MAX - seg.offset) {
            return ProvenanceStatus::SegmentBounds;
        }
        const uint64_t end = seg.offset + seg.length;
        if (end > file_size) {
            return ProvenanceStatus::SegmentBounds;
        }

        if (i > 0U) {
            const SegmentDescriptor & prev = segments[i - 1U];
            if (seg.offset < prev.offset) {
                return ProvenanceStatus::ReorderedSegment;
            }
            if (seg.offset < prev_end) {
                const bool exact_duplicate =
                        seg.offset == prev.offset &&
                        seg.length == prev.length &&
                        seg.dtype == prev.dtype &&
                        seg.quant == prev.quant &&
                        seg.sha256 == prev.sha256;
                return exact_duplicate ? ProvenanceStatus::DuplicateSegment
                                       : ProvenanceStatus::SegmentOverlap;
            }
        }
        prev_end = end;
    }
    return ProvenanceStatus::Ok;
}

ProvenanceStatus validate_manifest_core(const ModelManifest & m,
                                        const ProvenanceLimits & limits) {
    if (!validate_limits(limits)) {
        return ProvenanceStatus::InvalidArgument;
    }
    if (m.schema != kManifestSchema) {
        return ProvenanceStatus::SchemaMismatch;
    }
    ProvenanceStatus st = validate_manifest_text_fields(m, limits);
    if (st != ProvenanceStatus::Ok) {
        return st;
    }
    if (m.file_size > limits.max_file_bytes) {
        return ProvenanceStatus::LimitExceeded;
    }
    return validate_segments(m.segments, limits, m.file_size, true);
}

std::string manifest_body_json_impl(const ModelManifest & m) {
    std::string out;
    out.reserve(256U + m.model_name.size() + m.source.size() +
                m.license.size() + m.rights.size() + m.notes.size());
    out += "{\"schema\":";
    out += json_escape(m.schema);
    out += ",\"model_name\":";
    out += json_escape(m.model_name);
    out += ",\"format\":";
    out += json_escape(m.format);
    out += ",\"file_size\":";
    out += std::to_string(m.file_size);
    out += ",\"source\":";
    out += json_escape(field_or_missing(m.source));
    out += ",\"license\":";
    out += json_escape(field_or_missing(m.license));
    out += ",\"rights\":";
    out += json_escape(field_or_missing(m.rights));
    out += ",\"notes\":";
    out += json_escape(field_or_missing(m.notes));
    out += ",\"segment_count\":";
    out += std::to_string(static_cast<uint64_t>(m.segments.size()));
    out += ",\"segments\":[";
    for (size_t i = 0; i < m.segments.size(); ++i) {
        const SegmentDescriptor & seg = m.segments[i];
        if (i != 0U) {
            out.push_back(',');
        }
        out += "{\"index\":";
        out += std::to_string(static_cast<uint64_t>(i));
        out += ",\"name\":";
        out += json_escape(seg.name);
        out += ",\"offset\":";
        out += std::to_string(seg.offset);
        out += ",\"length\":";
        out += std::to_string(seg.length);
        out += ",\"dtype\":";
        out += json_escape(seg.dtype);
        out += ",\"quant\":";
        out += json_escape(field_or_missing(seg.quant));
        out += ",\"sha256\":";
        out += json_escape(seg.sha256);
        out.push_back('}');
    }
    out += "],\"merkle_root\":";
    out += json_escape(m.merkle_root);
    out.push_back('}');
    return out;
}

ProvenanceStatus seal_manifest_internal(ModelManifest & m,
                                        const ProvenanceLimits & limits) {
    ProvenanceStatus st = validate_manifest_core(m, limits);
    if (st != ProvenanceStatus::Ok) {
        return st;
    }
    m.merkle_root = manifest_merkle_root(m.segments);
    const std::string body = manifest_body_json_impl(m);
    m.manifest_sha256 = sha256_hex(body);
    if (manifest_to_json(m).size() > limits.max_json_bytes) {
        return ProvenanceStatus::LimitExceeded;
    }
    return ProvenanceStatus::Ok;
}

} // namespace

std::string manifest_body_json(const ModelManifest & manifest) {
    return manifest_body_json_impl(manifest);
}

std::string manifest_to_json(const ModelManifest & manifest) {
    std::string body = manifest_body_json_impl(manifest);
    if (!body.empty() && body.back() == '}') {
        body.pop_back();
    }
    body += ",\"manifest_sha256\":";
    body += json_escape(manifest.manifest_sha256);
    body.push_back('}');
    return body;
}

ProvenanceStatus make_manifest(const ManifestInput & input,
                               const ProvenanceLimits & limits,
                               ModelManifest * out,
                               std::string * reason) {
    if (out == nullptr) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    ModelManifest m;
    m.schema = kManifestSchema;
    m.model_name = input.model_name;
    m.format = input.format;
    m.file_size = input.file_size;
    m.source = input.source;
    m.license = input.license;
    m.rights = input.rights;
    m.notes = input.notes;
    m.segments = input.segments;

    const ProvenanceStatus st = seal_manifest_internal(m, limits);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }
    *out = std::move(m);
    set_reason(reason, ProvenanceStatus::Ok);
    return ProvenanceStatus::Ok;
}

ProvenanceStatus seal_manifest(ModelManifest * manifest,
                               const ProvenanceLimits & limits,
                               std::string * reason) {
    if (manifest == nullptr) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    ModelManifest copy = *manifest;
    const ProvenanceStatus st = seal_manifest_internal(copy, limits);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }
    *manifest = std::move(copy);
    set_reason(reason, ProvenanceStatus::Ok);
    return ProvenanceStatus::Ok;
}

ProvenanceStatus build_manifest_from_file(const FileManifestRequest & request,
                                          const ProvenanceLimits & limits,
                                          ModelManifest * out,
                                          std::string * reason) {
    if (out == nullptr) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    if (!validate_limits(limits)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    if (!valid_path(request.path, limits)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }

    uint64_t file_size = 0ULL;
    ProvenanceStatus st = probe_file_size(request.path, limits, &file_size,
                                          nullptr);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }

    // Validate metadata + layout using placeholder hashes before any read.
    ModelManifest provisional;
    provisional.schema = kManifestSchema;
    provisional.model_name = request.model_name;
    provisional.format = request.format;
    provisional.file_size = file_size;
    provisional.source = request.source;
    provisional.license = request.license;
    provisional.rights = request.rights;
    provisional.notes = request.notes;
    provisional.segments = request.segments;
    for (SegmentDescriptor & seg : provisional.segments) {
        seg.sha256.assign(64U, '0');
    }
    st = validate_manifest_core(provisional, limits);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }

    for (SegmentDescriptor & seg : provisional.segments) {
        HashResult hr;
        st = hash_file_segment(request.path, seg.offset, seg.length, limits,
                               &hr);
        if (st != ProvenanceStatus::Ok) {
            set_reason(reason, st);
            return st;
        }
        seg.sha256 = hr.sha256;
    }

    st = seal_manifest_internal(provisional, limits);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }
    *out = std::move(provisional);
    set_reason(reason, ProvenanceStatus::Ok);
    return ProvenanceStatus::Ok;
}

// ---------------------------------------------------------------------------
// Strict canonical JSON parser
// ---------------------------------------------------------------------------

namespace {

struct JValue {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bool_v = false;
    uint64_t num_v = 0;
    std::string str_v;
    std::vector<JValue> arr_v;
    std::vector<std::pair<std::string, JValue>> obj_v;
};

class JsonParser {
public:
    JsonParser(const std::string & text, const ProvenanceLimits & limits)
        : text_(text), limits_(limits), pos_(0U), depth_(0U), nodes_(0U) {}

    ProvenanceStatus parse(JValue * out) {
        skip_ws();
        if (!parse_value(out)) {
            return status_;
        }
        skip_ws();
        if (pos_ != text_.size()) {
            status_ = ProvenanceStatus::MalformedManifest;
            return status_;
        }
        return ProvenanceStatus::Ok;
    }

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

    bool fail(ProvenanceStatus st) noexcept {
        status_ = st;
        return false;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7fU) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7ffU) {
            out.push_back(static_cast<char>(0xc0U | (cp >> 6U)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3fU)));
        } else if (cp <= 0xffffU) {
            out.push_back(static_cast<char>(0xe0U | (cp >> 12U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3fU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3fU)));
        } else {
            out.push_back(static_cast<char>(0xf0U | (cp >> 18U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3fU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3fU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3fU)));
        }
    }

    bool parse_hex4(uint32_t * out) {
        if (pos_ + 4U > text_.size()) {
            return fail(ProvenanceStatus::MalformedManifest);
        }
        uint32_t v = 0U;
        for (size_t i = 0; i < 4U; ++i) {
            const char c = text_[pos_ + i];
            uint32_t d = 0U;
            if (c >= '0' && c <= '9') {
                d = static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                d = static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                d = static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return fail(ProvenanceStatus::MalformedManifest);
            }
            v = (v << 4U) | d;
        }
        pos_ += 4U;
        *out = v;
        return true;
    }

    bool parse_string(std::string * out) {
        if (pos_ >= text_.size() || text_[pos_] != '"') {
            return fail(ProvenanceStatus::MalformedManifest);
        }
        ++pos_;
        std::string s;
        while (pos_ < text_.size()) {
            const unsigned char c = static_cast<unsigned char>(text_[pos_++]);
            if (c == '"') {
                *out = std::move(s);
                return true;
            }
            if (c < 0x20U) {
                return fail(ProvenanceStatus::MalformedManifest);
            }
            if (c != '\\') {
                s.push_back(static_cast<char>(c));
                if (s.size() > limits_.max_json_bytes) {
                    return fail(ProvenanceStatus::LimitExceeded);
                }
                continue;
            }
            if (pos_ >= text_.size()) {
                return fail(ProvenanceStatus::MalformedManifest);
            }
            const char esc = text_[pos_++];
            switch (esc) {
                case '"':  s.push_back('"'); break;
                case '\\': s.push_back('\\'); break;
                case '/':  s.push_back('/'); break;
                case 'b':  s.push_back('\b'); break;
                case 'f':  s.push_back('\f'); break;
                case 'n':  s.push_back('\n'); break;
                case 'r':  s.push_back('\r'); break;
                case 't':  s.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0U;
                    if (!parse_hex4(&cp)) {
                        return false;
                    }
                    if (cp >= 0xd800U && cp <= 0xdbffU) {
                        if (pos_ + 2U > text_.size() ||
                            text_[pos_] != '\\' || text_[pos_ + 1U] != 'u') {
                            return fail(ProvenanceStatus::MalformedManifest);
                        }
                        pos_ += 2U;
                        uint32_t low = 0U;
                        if (!parse_hex4(&low)) {
                            return false;
                        }
                        if (low < 0xdc00U || low > 0xdfffU) {
                            return fail(ProvenanceStatus::MalformedManifest);
                        }
                        cp = 0x10000U + ((cp - 0xd800U) << 10U) +
                             (low - 0xdc00U);
                    } else if (cp >= 0xdc00U && cp <= 0xdfffU) {
                        return fail(ProvenanceStatus::MalformedManifest);
                    }
                    append_utf8(s, cp);
                    break;
                }
                default:
                    return fail(ProvenanceStatus::MalformedManifest);
            }
            if (s.size() > limits_.max_json_bytes) {
                return fail(ProvenanceStatus::LimitExceeded);
            }
        }
        return fail(ProvenanceStatus::MalformedManifest);
    }

    bool parse_number(uint64_t * out) {
        if (pos_ >= text_.size() ||
            !(text_[pos_] >= '0' && text_[pos_] <= '9')) {
            return fail(ProvenanceStatus::MalformedManifest);
        }
        uint64_t v = 0ULL;
        const size_t start = pos_;
        while (pos_ < text_.size() &&
               text_[pos_] >= '0' && text_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(text_[pos_] - '0');
            if (v > (UINT64_MAX - d) / 10ULL) {
                return fail(ProvenanceStatus::LimitExceeded);
            }
            v = v * 10ULL + d;
            ++pos_;
        }
        if (pos_ - start > 1U && text_[start] == '0') {
            return fail(ProvenanceStatus::MalformedManifest);
        }
        if (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == '.' || c == 'e' || c == 'E') {
                return fail(ProvenanceStatus::MalformedManifest);
            }
        }
        *out = v;
        return true;
    }

    bool parse_value(JValue * out) {
        if (++nodes_ > kMaxJsonNodes) {
            return fail(ProvenanceStatus::LimitExceeded);
        }
        if (depth_ >= kMaxJsonDepth) {
            return fail(ProvenanceStatus::LimitExceeded);
        }
        skip_ws();
        if (pos_ >= text_.size()) {
            return fail(ProvenanceStatus::MalformedManifest);
        }
        const char c = text_[pos_];
        if (c == '{') {
            return parse_object(out);
        }
        if (c == '[') {
            return parse_array(out);
        }
        if (c == '"') {
            out->kind = JValue::Kind::String;
            return parse_string(&out->str_v);
        }
        if (c >= '0' && c <= '9') {
            out->kind = JValue::Kind::Number;
            return parse_number(&out->num_v);
        }
        if (c == 't') {
            if (text_.compare(pos_, 4U, "true") != 0) {
                return fail(ProvenanceStatus::MalformedManifest);
            }
            pos_ += 4U;
            out->kind = JValue::Kind::Bool;
            out->bool_v = true;
            return true;
        }
        if (c == 'f') {
            if (text_.compare(pos_, 5U, "false") != 0) {
                return fail(ProvenanceStatus::MalformedManifest);
            }
            pos_ += 5U;
            out->kind = JValue::Kind::Bool;
            out->bool_v = false;
            return true;
        }
        if (c == 'n') {
            if (text_.compare(pos_, 4U, "null") != 0) {
                return fail(ProvenanceStatus::MalformedManifest);
            }
            pos_ += 4U;
            out->kind = JValue::Kind::Null;
            return true;
        }
        return fail(ProvenanceStatus::MalformedManifest);
    }

    bool parse_object(JValue * out) {
        ++pos_; // '{'
        ++depth_;
        out->kind = JValue::Kind::Object;
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
            --depth_;
            return true;
        }
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_string(&key)) {
                return false;
            }
            for (const auto & kv : out->obj_v) {
                if (kv.first == key) {
                    return fail(ProvenanceStatus::MalformedManifest);
                }
            }
            if (out->obj_v.size() >= 64U) {
                return fail(ProvenanceStatus::LimitExceeded);
            }
            skip_ws();
            if (pos_ >= text_.size() || text_[pos_] != ':') {
                return fail(ProvenanceStatus::MalformedManifest);
            }
            ++pos_;
            JValue value;
            if (!parse_value(&value)) {
                return false;
            }
            out->obj_v.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (pos_ >= text_.size()) {
                return fail(ProvenanceStatus::MalformedManifest);
            }
            if (text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (text_[pos_] == '}') {
                ++pos_;
                --depth_;
                return true;
            }
            return fail(ProvenanceStatus::MalformedManifest);
        }
    }

    bool parse_array(JValue * out) {
        ++pos_; // '['
        ++depth_;
        out->kind = JValue::Kind::Array;
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            ++pos_;
            --depth_;
            return true;
        }
        for (;;) {
            JValue value;
            if (!parse_value(&value)) {
                return false;
            }
            out->arr_v.push_back(std::move(value));
            if (static_cast<uint64_t>(out->arr_v.size()) >
                limits_.max_segments + 4ULL) {
                return fail(ProvenanceStatus::LimitExceeded);
            }
            skip_ws();
            if (pos_ >= text_.size()) {
                return fail(ProvenanceStatus::MalformedManifest);
            }
            if (text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (text_[pos_] == ']') {
                ++pos_;
                --depth_;
                return true;
            }
            return fail(ProvenanceStatus::MalformedManifest);
        }
    }

    const std::string & text_;
    const ProvenanceLimits & limits_;
    size_t pos_;
    size_t depth_;
    uint64_t nodes_;
    ProvenanceStatus status_ = ProvenanceStatus::Ok;
};

const JValue * obj_get(const JValue & obj, const char * key) noexcept {
    if (obj.kind != JValue::Kind::Object) {
        return nullptr;
    }
    for (const auto & kv : obj.obj_v) {
        if (kv.first == key) {
            return &kv.second;
        }
    }
    return nullptr;
}

bool obj_has_exact_keys(const JValue & obj,
                        const char * const * keys,
                        size_t key_count) noexcept {
    if (obj.kind != JValue::Kind::Object || obj.obj_v.size() != key_count) {
        return false;
    }
    for (const auto & kv : obj.obj_v) {
        bool found = false;
        for (size_t i = 0; i < key_count; ++i) {
            if (kv.first == keys[i]) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

bool get_string(const JValue & obj, const char * key, std::string * out) {
    const JValue * v = obj_get(obj, key);
    if (v == nullptr || v->kind != JValue::Kind::String) {
        return false;
    }
    *out = v->str_v;
    return true;
}

bool get_optional_string(const JValue & obj, const char * key,
                         std::string * out) {
    std::string raw;
    if (!get_string(obj, key, &raw)) {
        return false;
    }
    if (raw == "NODATA:missing") {
        out->clear();
    } else {
        *out = std::move(raw);
    }
    return true;
}

bool get_u64(const JValue & obj, const char * key, uint64_t * out) {
    const JValue * v = obj_get(obj, key);
    if (v == nullptr || v->kind != JValue::Kind::Number) {
        return false;
    }
    *out = v->num_v;
    return true;
}

} // namespace

ProvenanceStatus manifest_from_json(const std::string & json,
                                    const ProvenanceLimits & limits,
                                    ModelManifest * out,
                                    std::string * reason) {
    if (out == nullptr) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    if (!validate_limits(limits)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    if (json.size() > limits.max_json_bytes) {
        set_reason(reason, ProvenanceStatus::LimitExceeded);
        return ProvenanceStatus::LimitExceeded;
    }

    JsonParser parser(json, limits);
    JValue root;
    ProvenanceStatus st = parser.parse(&root);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }
    if (root.kind != JValue::Kind::Object) {
        set_reason(reason, ProvenanceStatus::MalformedManifest);
        return ProvenanceStatus::MalformedManifest;
    }

    static const char * const kRootKeys[] = {
        "schema", "model_name", "format", "file_size", "source", "license",
        "rights", "notes", "segment_count", "segments", "merkle_root",
        "manifest_sha256",
    };
    if (!obj_has_exact_keys(root, kRootKeys,
                            sizeof(kRootKeys) / sizeof(kRootKeys[0]))) {
        set_reason(reason, ProvenanceStatus::MalformedManifest);
        return ProvenanceStatus::MalformedManifest;
    }

    std::string schema;
    if (!get_string(root, "schema", &schema)) {
        set_reason(reason, ProvenanceStatus::MalformedManifest);
        return ProvenanceStatus::MalformedManifest;
    }
    if (schema != kManifestSchema) {
        set_reason(reason, ProvenanceStatus::SchemaMismatch);
        return ProvenanceStatus::SchemaMismatch;
    }

    ModelManifest m;
    m.schema = schema;
    uint64_t segment_count = 0ULL;
    if (!get_string(root, "model_name", &m.model_name) ||
        !get_string(root, "format", &m.format) ||
        !get_u64(root, "file_size", &m.file_size) ||
        !get_optional_string(root, "source", &m.source) ||
        !get_optional_string(root, "license", &m.license) ||
        !get_optional_string(root, "rights", &m.rights) ||
        !get_optional_string(root, "notes", &m.notes) ||
        !get_u64(root, "segment_count", &segment_count) ||
        !get_string(root, "merkle_root", &m.merkle_root) ||
        !get_string(root, "manifest_sha256", &m.manifest_sha256)) {
        set_reason(reason, ProvenanceStatus::MalformedManifest);
        return ProvenanceStatus::MalformedManifest;
    }

    const JValue * segs_val = obj_get(root, "segments");
    if (segs_val == nullptr || segs_val->kind != JValue::Kind::Array) {
        set_reason(reason, ProvenanceStatus::MalformedManifest);
        return ProvenanceStatus::MalformedManifest;
    }
    if (segment_count > static_cast<uint64_t>(segs_val->arr_v.size())) {
        set_reason(reason, ProvenanceStatus::MissingSegment);
        return ProvenanceStatus::MissingSegment;
    }
    if (segment_count < static_cast<uint64_t>(segs_val->arr_v.size())) {
        set_reason(reason, ProvenanceStatus::UnexpectedSegment);
        return ProvenanceStatus::UnexpectedSegment;
    }
    if (segment_count > limits.max_segments) {
        set_reason(reason, ProvenanceStatus::LimitExceeded);
        return ProvenanceStatus::LimitExceeded;
    }

    static const char * const kSegKeys[] = {
        "index", "name", "offset", "length", "dtype", "quant", "sha256",
    };
    m.segments.reserve(segs_val->arr_v.size());
    for (size_t i = 0; i < segs_val->arr_v.size(); ++i) {
        const JValue & sv = segs_val->arr_v[i];
        if (!obj_has_exact_keys(sv, kSegKeys,
                                sizeof(kSegKeys) / sizeof(kSegKeys[0]))) {
            set_reason(reason, ProvenanceStatus::MalformedManifest);
            return ProvenanceStatus::MalformedManifest;
        }
        uint64_t index = 0ULL;
        SegmentDescriptor seg;
        if (!get_u64(sv, "index", &index) ||
            !get_string(sv, "name", &seg.name) ||
            !get_u64(sv, "offset", &seg.offset) ||
            !get_u64(sv, "length", &seg.length) ||
            !get_string(sv, "dtype", &seg.dtype) ||
            !get_optional_string(sv, "quant", &seg.quant) ||
            !get_string(sv, "sha256", &seg.sha256)) {
            set_reason(reason, ProvenanceStatus::MalformedManifest);
            return ProvenanceStatus::MalformedManifest;
        }
        if (index != static_cast<uint64_t>(i)) {
            set_reason(reason, ProvenanceStatus::ReorderedSegment);
            return ProvenanceStatus::ReorderedSegment;
        }
        m.segments.push_back(std::move(seg));
    }

    VerifyReport report;
    st = verify_manifest(m, limits, &report);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }
    *out = std::move(m);
    set_reason(reason, ProvenanceStatus::Ok);
    return ProvenanceStatus::Ok;
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

namespace {

void init_report(VerifyReport * report, ProvenanceStatus st) {
    if (report == nullptr) {
        return;
    }
    *report = VerifyReport{};
    report->status = st;
    report->reason = provenance_status_reason(st);
}

void set_report_status(VerifyReport * report, ProvenanceStatus st) {
    if (report == nullptr) {
        return;
    }
    report->status = st;
    report->reason = provenance_status_reason(st);
}

} // namespace

ProvenanceStatus verify_manifest(const ModelManifest & manifest,
                                 const ProvenanceLimits & limits,
                                 VerifyReport * report) {
    init_report(report, ProvenanceStatus::InvalidArgument);
    ProvenanceStatus st = validate_manifest_core(manifest, limits);
    if (st != ProvenanceStatus::Ok) {
        set_report_status(report, st);
        return st;
    }
    if (manifest_to_json(manifest).size() > limits.max_json_bytes) {
        set_report_status(report, ProvenanceStatus::LimitExceeded);
        return ProvenanceStatus::LimitExceeded;
    }

    const std::string body = manifest_body_json(manifest);
    const std::string computed_digest = sha256_hex(body);
    if (manifest.manifest_sha256 != computed_digest) {
        set_report_status(report, ProvenanceStatus::ManifestDigestMismatch);
        return ProvenanceStatus::ManifestDigestMismatch;
    }
    if (report != nullptr) {
        report->digest_valid = true;
    }

    const std::string computed_merkle = manifest_merkle_root(manifest.segments);
    if (manifest.merkle_root != computed_merkle) {
        set_report_status(report, ProvenanceStatus::MerkleMismatch);
        return ProvenanceStatus::MerkleMismatch;
    }
    if (report != nullptr) {
        report->merkle_valid = true;
        report->manifest_valid = true;
        report->segments_checked =
                static_cast<uint64_t>(manifest.segments.size());
        report->status = ProvenanceStatus::Ok;
        report->reason = provenance_status_reason(ProvenanceStatus::Ok);
    }
    return ProvenanceStatus::Ok;
}

ProvenanceStatus verify_manifest_against_file(
        const ModelManifest & manifest,
        const std::string & path,
        const ProvenanceLimits & limits,
        VerifyReport * report) {
    init_report(report, ProvenanceStatus::InvalidArgument);
    ProvenanceStatus st = verify_manifest(manifest, limits, report);
    if (st != ProvenanceStatus::Ok) {
        return st;
    }
    if (report != nullptr) {
        report->segments_checked = 0ULL;
        report->bytes_checked = 0ULL;
        report->first_failure_index = 0ULL;
        report->first_failure_segment.clear();
    }
    if (!valid_path(path, limits)) {
        set_report_status(report, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }

    uint64_t actual_size = 0ULL;
    st = probe_file_size(path, limits, &actual_size, nullptr);
    if (st != ProvenanceStatus::Ok) {
        set_report_status(report, st);
        return st;
    }
    if (actual_size < manifest.file_size) {
        set_report_status(report, ProvenanceStatus::TruncatedFile);
        return ProvenanceStatus::TruncatedFile;
    }
    if (actual_size > manifest.file_size) {
        set_report_status(report, ProvenanceStatus::FileSizeMismatch);
        return ProvenanceStatus::FileSizeMismatch;
    }

    for (size_t i = 0; i < manifest.segments.size(); ++i) {
        const SegmentDescriptor & seg = manifest.segments[i];
        HashResult hr;
        st = hash_file_segment(path, seg.offset, seg.length, limits, &hr);
        if (st != ProvenanceStatus::Ok) {
            if (report != nullptr) {
                report->first_failure_index = static_cast<uint64_t>(i);
                report->first_failure_segment = seg.name;
            }
            set_report_status(report, st);
            return st;
        }
        if (hr.sha256 != seg.sha256) {
            if (report != nullptr) {
                report->first_failure_index = static_cast<uint64_t>(i);
                report->first_failure_segment = seg.name;
            }
            set_report_status(report, ProvenanceStatus::ChangedSegment);
            return ProvenanceStatus::ChangedSegment;
        }
        if (report != nullptr) {
            report->segments_checked = static_cast<uint64_t>(i) + 1U;
            report->bytes_checked += seg.length;
        }
    }
    if (report != nullptr) {
        report->file_checked = true;
        report->status = ProvenanceStatus::Ok;
        report->reason = provenance_status_reason(ProvenanceStatus::Ok);
    }
    return ProvenanceStatus::Ok;
}

ProvenanceStatus verify_segments_against_manifest(
        const ModelManifest & manifest,
        const std::vector<SegmentDescriptor> & observed,
        const ProvenanceLimits & limits,
        VerifyReport * report) {
    init_report(report, ProvenanceStatus::InvalidArgument);
    ProvenanceStatus st = verify_manifest(manifest, limits, report);
    if (st != ProvenanceStatus::Ok) {
        return st;
    }
    if (static_cast<uint64_t>(observed.size()) > limits.max_segments) {
        set_report_status(report, ProvenanceStatus::LimitExceeded);
        return ProvenanceStatus::LimitExceeded;
    }
    if (report != nullptr) {
        report->segments_checked = 0ULL;
        report->bytes_checked = 0ULL;
    }

    std::map<std::string, size_t> observed_names;
    for (size_t i = 0; i < observed.size(); ++i) {
        const SegmentDescriptor & seg = observed[i];
        if (seg.name.empty() || seg.name.size() > limits.max_name_bytes ||
            has_control_chars(seg.name, false) ||
            seg.dtype.size() > limits.max_dtype_bytes ||
            seg.quant.size() > limits.max_quant_bytes ||
            has_control_chars(seg.dtype, false) ||
            has_control_chars(seg.quant, false)) {
            const ProvenanceStatus bad_st =
                    (seg.name.size() > limits.max_name_bytes ||
                     seg.dtype.size() > limits.max_dtype_bytes ||
                     seg.quant.size() > limits.max_quant_bytes)
                            ? ProvenanceStatus::LimitExceeded
                            : ProvenanceStatus::MalformedSegment;
            set_report_status(report, bad_st);
            return bad_st;
        }
        if (contains_secret_material(seg.name) ||
            contains_secret_material(seg.dtype) ||
            contains_secret_material(seg.quant)) {
            set_report_status(report, ProvenanceStatus::SecretMaterial);
            return ProvenanceStatus::SecretMaterial;
        }
        if (!observed_names.emplace(seg.name, i).second) {
            if (report != nullptr) {
                report->first_failure_index = static_cast<uint64_t>(i);
                report->first_failure_segment = seg.name;
            }
            set_report_status(report, ProvenanceStatus::DuplicateSegment);
            return ProvenanceStatus::DuplicateSegment;
        }
    }

    std::map<std::string, size_t> manifest_names;
    for (size_t i = 0; i < manifest.segments.size(); ++i) {
        manifest_names.emplace(manifest.segments[i].name, i);
    }
    for (const auto & kv : manifest_names) {
        if (observed_names.find(kv.first) == observed_names.end()) {
            if (report != nullptr) {
                report->first_failure_index =
                        static_cast<uint64_t>(kv.second);
                report->first_failure_segment = kv.first;
            }
            set_report_status(report, ProvenanceStatus::MissingSegment);
            return ProvenanceStatus::MissingSegment;
        }
    }
    for (const auto & kv : observed_names) {
        if (manifest_names.find(kv.first) == manifest_names.end()) {
            if (report != nullptr) {
                report->first_failure_index =
                        static_cast<uint64_t>(kv.second);
                report->first_failure_segment = kv.first;
            }
            set_report_status(report, ProvenanceStatus::UnexpectedSegment);
            return ProvenanceStatus::UnexpectedSegment;
        }
    }
    for (size_t i = 0; i < manifest.segments.size(); ++i) {
        if (observed[i].name != manifest.segments[i].name) {
            if (report != nullptr) {
                report->first_failure_index = static_cast<uint64_t>(i);
                report->first_failure_segment = observed[i].name;
            }
            set_report_status(report, ProvenanceStatus::ReorderedSegment);
            return ProvenanceStatus::ReorderedSegment;
        }
    }
    for (size_t i = 0; i < manifest.segments.size(); ++i) {
        const SegmentDescriptor & expected = manifest.segments[i];
        const SegmentDescriptor & got = observed[i];
        if (got.offset != expected.offset ||
            got.length != expected.length ||
            got.dtype != expected.dtype ||
            got.quant != expected.quant ||
            got.sha256 != expected.sha256) {
            if (report != nullptr) {
                report->first_failure_index = static_cast<uint64_t>(i);
                report->first_failure_segment = expected.name;
            }
            set_report_status(report, ProvenanceStatus::ChangedSegment);
            return ProvenanceStatus::ChangedSegment;
        }
        if (report != nullptr) {
            report->segments_checked = static_cast<uint64_t>(i) + 1U;
            report->bytes_checked += expected.length;
        }
    }
    if (report != nullptr) {
        report->status = ProvenanceStatus::Ok;
        report->reason = provenance_status_reason(ProvenanceStatus::Ok);
    }
    return ProvenanceStatus::Ok;
}

ProvenanceStatus verify_manifest_json_against_file(
        const std::string & json,
        const std::string & path,
        const ProvenanceLimits & limits,
        VerifyReport * report) {
    init_report(report, ProvenanceStatus::InvalidArgument);
    ModelManifest manifest;
    std::string reason;
    ProvenanceStatus st = manifest_from_json(json, limits, &manifest, &reason);
    if (st != ProvenanceStatus::Ok) {
        set_report_status(report, st);
        return st;
    }
    return verify_manifest_against_file(manifest, path, limits, report);
}

// ---------------------------------------------------------------------------
// Bounded in-memory manifest store
// ---------------------------------------------------------------------------

ManifestStore::ManifestStore(const ProvenanceLimits & limits)
    : limits_(limits) {}

ProvenanceStatus ManifestStore::put(const ModelManifest & manifest,
                                    std::string * reason) {
    if (!validate_limits(limits_)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    const ProvenanceStatus st = verify_manifest(manifest, limits_, nullptr);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }
    for (auto & kv : entries_) {
        if (kv.first == manifest.manifest_sha256) {
            kv.second = manifest;
            set_reason(reason, ProvenanceStatus::Ok);
            return ProvenanceStatus::Ok;
        }
    }
    if (static_cast<uint64_t>(entries_.size()) >= limits_.max_cache_entries) {
        entries_.erase(entries_.begin());
    }
    entries_.emplace_back(manifest.manifest_sha256, manifest);
    set_reason(reason, ProvenanceStatus::Ok);
    return ProvenanceStatus::Ok;
}

ProvenanceStatus ManifestStore::put_json(const std::string & json,
                                         std::string * reason) {
    if (!validate_limits(limits_)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    ModelManifest manifest;
    ProvenanceStatus st = manifest_from_json(json, limits_, &manifest, nullptr);
    if (st != ProvenanceStatus::Ok) {
        set_reason(reason, st);
        return st;
    }
    return put(manifest, reason);
}

ProvenanceStatus ManifestStore::get(const std::string & manifest_sha256,
                                    ModelManifest * out,
                                    std::string * reason) const {
    if (!validate_limits(limits_)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    if (out == nullptr || !is_lower_hex_64(manifest_sha256)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    for (const auto & kv : entries_) {
        if (kv.first == manifest_sha256) {
            *out = kv.second;
            set_reason(reason, ProvenanceStatus::Ok);
            return ProvenanceStatus::Ok;
        }
    }
    set_reason(reason, ProvenanceStatus::CacheMiss);
    return ProvenanceStatus::CacheMiss;
}

bool ManifestStore::contains(const std::string & manifest_sha256) const noexcept {
    if (!is_lower_hex_64(manifest_sha256)) {
        return false;
    }
    for (const auto & kv : entries_) {
        if (kv.first == manifest_sha256) {
            return true;
        }
    }
    return false;
}

bool ManifestStore::erase(const std::string & manifest_sha256) {
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].first == manifest_sha256) {
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
            return true;
        }
    }
    return false;
}

void ManifestStore::clear() noexcept {
    entries_.clear();
}

size_t ManifestStore::size() const noexcept {
    return entries_.size();
}

std::vector<std::string> ManifestStore::keys() const {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto & kv : entries_) {
        out.push_back(kv.first);
    }
    std::sort(out.begin(), out.end());
    return out;
}

ProvenanceStatus ManifestStore::serialize(std::string * out,
                                          std::string * reason) const {
    if (!validate_limits(limits_)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    if (out == nullptr) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    std::vector<std::string> sorted = keys();
    std::string data;
    for (const std::string & key : sorted) {
        const ModelManifest * manifest = nullptr;
        for (const auto & kv : entries_) {
            if (kv.first == key) {
                manifest = &kv.second;
                break;
            }
        }
        if (manifest == nullptr) {
            set_reason(reason, ProvenanceStatus::CacheMiss);
            return ProvenanceStatus::CacheMiss;
        }
        const std::string line = manifest_to_json(*manifest);
        if (line.size() > limits_.max_json_bytes) {
            set_reason(reason, ProvenanceStatus::LimitExceeded);
            return ProvenanceStatus::LimitExceeded;
        }
        if (!data.empty()) {
            data.push_back('\n');
        }
        data += line;
    }
    *out = std::move(data);
    set_reason(reason, ProvenanceStatus::Ok);
    return ProvenanceStatus::Ok;
}

ProvenanceStatus ManifestStore::deserialize(const std::string & data,
                                            std::string * reason) {
    if (!validate_limits(limits_)) {
        set_reason(reason, ProvenanceStatus::InvalidArgument);
        return ProvenanceStatus::InvalidArgument;
    }
    std::vector<std::pair<std::string, ModelManifest>> loaded;

    if (!data.empty()) {
        size_t start = 0U;
        size_t line_no = 0U;
        while (start <= data.size()) {
            size_t end = data.find('\n', start);
            const bool last = end == std::string::npos;
            if (last) {
                end = data.size();
            }
            // Tolerate a single trailing newline; reject blank interior lines.
            if (start == data.size() && last && line_no > 0U) {
                break;
            }
            if (end == start) {
                set_reason(reason, ProvenanceStatus::MalformedManifest);
                return ProvenanceStatus::MalformedManifest;
            }
            const std::string line = data.substr(start, end - start);
            ModelManifest manifest;
            ProvenanceStatus st = manifest_from_json(line, limits_, &manifest,
                                                     nullptr);
            if (st != ProvenanceStatus::Ok) {
                set_reason(reason, st);
                return st;
            }
            for (const auto & kv : loaded) {
                if (kv.first == manifest.manifest_sha256) {
                    set_reason(reason, ProvenanceStatus::DuplicateManifest);
                    return ProvenanceStatus::DuplicateManifest;
                }
            }
            if (static_cast<uint64_t>(loaded.size()) >=
                limits_.max_cache_entries) {
                set_reason(reason, ProvenanceStatus::LimitExceeded);
                return ProvenanceStatus::LimitExceeded;
            }
            loaded.emplace_back(manifest.manifest_sha256,
                                std::move(manifest));
            ++line_no;
            if (last) {
                break;
            }
            start = end + 1U;
        }
    }
    entries_.swap(loaded);
    set_reason(reason, ProvenanceStatus::Ok);
    return ProvenanceStatus::Ok;
}

} // namespace model_provenance
} // namespace cyber_llama
