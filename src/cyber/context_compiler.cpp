#include "cyber_llama/context_compiler.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace context_compiler {

namespace {

// ---------------------------------------------------------------------------
// SHA-256 (self-contained, deterministic)
// ---------------------------------------------------------------------------

class Sha256 {
public:
    Sha256()
        : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
          length_(0), block_len_(0) {
        std::memset(block_, 0, sizeof(block_));
    }

    void update(const unsigned char * data, size_t length) {
        length_ += length;
        while (length > 0) {
            const size_t take = std::min(length, sizeof(block_) - block_len_);
            std::memcpy(block_ + block_len_, data, take);
            block_len_ += take;
            data += take;
            length -= take;
            if (block_len_ == sizeof(block_)) {
                compress(block_);
                block_len_ = 0;
            }
        }
    }

    void update(const std::string & text) {
        update(reinterpret_cast<const unsigned char *>(text.data()), text.size());
    }

    std::string hex() {
        const uint64_t bit_length = length_ * 8u;
        const unsigned char marker = 0x80;
        update(&marker, 1);
        const unsigned char zero = 0;
        while (block_len_ != 56) {
            update(&zero, 1);
        }
        unsigned char length_bytes[8];
        for (int i = 0; i < 8; ++i) {
            length_bytes[i] = static_cast<unsigned char>((bit_length >> (56 - 8 * i)) & 0xffu);
        }
        update(length_bytes, 8);

        static const char * digits = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t word : h_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(digits[(word >> shift) & 0xfu]);
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const unsigned char * data) {
        static const uint32_t k[64] = {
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
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(data[4 * i]) << 24) |
                   (static_cast<uint32_t>(data[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(data[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(data[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8];
    uint64_t length_;
    unsigned char block_[64];
    size_t block_len_;
};

std::string sha256_hex(const std::string & text) {
    Sha256 state;
    state.update(text);
    return state.hex();
}

uint64_t fnv1a(const void * data, size_t length) noexcept {
    const unsigned char * p = static_cast<const unsigned char *>(data);
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < length; ++i) {
        hash ^= static_cast<uint64_t>(p[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------

void json_escape_into(std::string & out, const std::string & value) {
    static const char * digits = "0123456789abcdef";
    for (unsigned char c : value) {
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
                    out.push_back(digits[(c >> 4) & 0xfu]);
                    out.push_back(digits[c & 0xfu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
}

void json_string(std::string & out, const std::string & value) {
    out.push_back('"');
    json_escape_into(out, value);
    out.push_back('"');
}

std::string fixed6(double value) {
    if (!std::isfinite(value)) {
        value = 0.0;
    }
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::fixed << std::setprecision(6) << value;
    return os.str();
}

// ---------------------------------------------------------------------------
// Text utilities
// ---------------------------------------------------------------------------

std::vector<std::string> split_words(const std::string & text, bool lower) {
    std::vector<std::string> words;
    std::string current;
    for (unsigned char c : text) {
        if (std::isalnum(c) != 0) {
            current.push_back(lower ? static_cast<char>(std::tolower(c))
                                    : static_cast<char>(c));
        } else if (!current.empty()) {
            words.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) {
        words.push_back(current);
    }
    return words;
}

std::string normalize_ws_lower(const std::string & text) {
    std::string out;
    bool pending_space = false;
    for (unsigned char c : text) {
        if (std::isspace(c) != 0) {
            pending_space = !out.empty();
            continue;
        }
        if (pending_space) {
            out.push_back(' ');
            pending_space = false;
        }
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

double token_entropy(const std::vector<std::string> & tokens) {
    if (tokens.empty()) {
        return 0.0;
    }
    std::map<std::string, uint32_t> counts;
    for (const std::string & token : tokens) {
        ++counts[token];
    }
    const double total = static_cast<double>(tokens.size());
    double entropy = 0.0;
    for (const auto & entry : counts) {
        const double p = static_cast<double>(entry.second) / total;
        entropy -= p * std::log2(p);
    }
    return entropy;
}

// Longest immediately-repeated block, in tokens. Periods are bounded to keep
// the scan deterministic and cheap on adversarial input.
uint32_t longest_adjacent_repeat(const std::vector<std::string> & tokens) {
    const size_t n = tokens.size();
    const size_t max_period = 32;
    uint32_t best = 0;
    for (size_t period = 1; period <= max_period && period < n; ++period) {
        size_t i = 0;
        while (i + period < n) {
            if (tokens[i] != tokens[i + period]) {
                ++i;
                continue;
            }
            size_t run = 0;
            while (i + run + period < n && tokens[i + run] == tokens[i + run + period]) {
                ++run;
            }
            if (run >= period) {
                const uint32_t span = static_cast<uint32_t>(run + period);
                best = std::max(best, span);
            }
            i += run + 1;
        }
    }
    return best;
}

double ngram_overlap(const std::vector<std::string> & query,
                     const std::vector<std::string> & context, uint32_t n) {
    if (n == 0 || query.size() < n) {
        return 0.0;
    }
    std::multiset<std::string> context_ngrams;
    for (size_t i = 0; i + n <= context.size(); ++i) {
        std::string key;
        for (uint32_t j = 0; j < n; ++j) {
            key += context[i + j];
            key.push_back('\x1f');
        }
        context_ngrams.insert(key);
    }
    const size_t total = query.size() - n + 1;
    size_t matched = 0;
    for (size_t i = 0; i + n <= query.size(); ++i) {
        std::string key;
        for (uint32_t j = 0; j < n; ++j) {
            key += query[i + j];
            key.push_back('\x1f');
        }
        auto it = context_ngrams.find(key);
        if (it != context_ngrams.end()) {
            context_ngrams.erase(it);
            ++matched;
        }
    }
    return static_cast<double>(matched) / static_cast<double>(total);
}

// Collapse immediately repeated word runs into one copy plus an explicit
// "[xN]" marker. The first copy is preserved verbatim; the marker names the
// omitted count, so no fact is invented and nothing is silently lost.
bool collapse_word_runs(std::string & text) {
    std::vector<std::string> words = split_words(text, false);
    if (words.size() < 4) {
        return false;
    }
    std::vector<std::string> out;
    bool changed = false;
    size_t i = 0;
    while (i < words.size()) {
        bool collapsed = false;
        for (size_t period = 1; period <= 8 && i + period < words.size(); ++period) {
            size_t copies = 1;
            while (i + copies * period + period <= words.size()) {
                bool same = true;
                for (size_t j = 0; j < period; ++j) {
                    if (words[i + copies * period + j] != words[i + j]) {
                        same = false;
                        break;
                    }
                }
                if (!same) {
                    break;
                }
                ++copies;
            }
            if (copies >= 2) {
                for (size_t j = 0; j < period; ++j) {
                    out.push_back(words[i + j]);
                }
                out.push_back("[x" + std::to_string(copies) + "]");
                i += copies * period;
                changed = true;
                collapsed = true;
                break;
            }
        }
        if (!collapsed) {
            out.push_back(words[i]);
            ++i;
        }
    }
    if (!changed) {
        return false;
    }
    std::string rebuilt;
    for (size_t k = 0; k < out.size(); ++k) {
        if (k != 0) {
            rebuilt.push_back(' ');
        }
        rebuilt += out[k];
    }
    text = rebuilt;
    return true;
}

// Drop later duplicates of an identical non-empty line (keep the first copy).
bool dedupe_lines(std::string & text) {
    std::vector<std::string> lines;
    std::string current;
    for (char c : text) {
        if (c == '\n') {
            lines.push_back(current);
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    lines.push_back(current);

    std::set<std::string> seen;
    std::vector<std::string> kept;
    bool changed = false;
    for (const std::string & line : lines) {
        if (!line.empty() && !seen.insert(line).second) {
            changed = true;
            continue;
        }
        kept.push_back(line);
    }
    if (!changed) {
        return false;
    }
    std::string rebuilt;
    for (size_t i = 0; i < kept.size(); ++i) {
        if (i != 0) {
            rebuilt.push_back('\n');
        }
        rebuilt += kept[i];
    }
    text = rebuilt;
    return true;
}

size_t replace_all(std::string & text, const std::string & needle,
                   const std::string & replacement) {
    if (needle.empty()) {
        return 0;
    }
    size_t count = 0;
    size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        text.replace(pos, needle.size(), replacement);
        pos += replacement.size();
        ++count;
    }
    return count;
}

// Back off to a UTF-8 code point boundary.
size_t utf8_floor(const std::string & text, size_t index) {
    while (index > 0 && index < text.size() &&
           (static_cast<unsigned char>(text[index]) & 0xc0u) == 0x80u) {
        --index;
    }
    return index;
}

size_t utf8_ceil(const std::string & text, size_t index) {
    while (index < text.size() &&
           (static_cast<unsigned char>(text[index]) & 0xc0u) == 0x80u) {
        ++index;
    }
    return index;
}

// ---------------------------------------------------------------------------
// Secret scanning / redaction
// ---------------------------------------------------------------------------

struct SecretRange {
    size_t begin = 0;
    size_t end = 0;
    std::string kind;
};

bool token_char(unsigned char c) {
    return std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.' || c == '+' ||
           c == '/' || c == '=';
}

void push_range(std::vector<SecretRange> & ranges, size_t begin, size_t end,
                const char * kind) {
    if (end > begin) {
        SecretRange range;
        range.begin = begin;
        range.end = end;
        range.kind = kind;
        ranges.push_back(range);
    }
}

bool ascii_ieq(const std::string & text, size_t pos, const char * needle) {
    const size_t n = std::strlen(needle);
    if (pos + n > text.size()) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower(static_cast<unsigned char>(text[pos + i])) !=
            std::tolower(static_cast<unsigned char>(needle[i]))) {
            return false;
        }
    }
    return true;
}

std::vector<SecretRange> scan_secrets(const std::string & text) {
    std::vector<SecretRange> ranges;

    // Private key blocks.
    size_t pos = 0;
    while ((pos = text.find("-----BEGIN", pos)) != std::string::npos) {
        size_t header_end = text.find("-----", pos + 10);
        if (header_end == std::string::npos) {
            break;
        }
        header_end += 5;
        const size_t key_at = text.find("PRIVATE KEY", pos);
        if (key_at == std::string::npos || key_at > header_end) {
            pos = header_end;
            continue;
        }
        size_t end = text.find("-----END", header_end);
        if (end == std::string::npos) {
            end = text.size();
        } else {
            size_t tail = text.find("-----", end + 8);
            end = (tail == std::string::npos) ? text.size() : tail + 5;
        }
        push_range(ranges, pos, end, "private-key");
        pos = end;
    }

    // Cloud access key ids.
    pos = 0;
    while ((pos = text.find("AKIA", pos)) != std::string::npos) {
        size_t end = pos + 4;
        while (end < text.size() && end < pos + 20 &&
               ((text[end] >= 'A' && text[end] <= 'Z') ||
                (text[end] >= '0' && text[end] <= '9'))) {
            ++end;
        }
        if (end == pos + 20) {
            push_range(ranges, pos, end, "aws-access-key");
        }
        pos += 4;
    }

    // sk-... / ghp_... / xoxb-... style tokens.
    const char * prefixes[] = {"sk-", "ghp_", "xoxb-"};
    for (const char * prefix : prefixes) {
        const size_t plen = std::strlen(prefix);
        pos = 0;
        while ((pos = text.find(prefix, pos)) != std::string::npos) {
            size_t end = pos + plen;
            while (end < text.size() && token_char(static_cast<unsigned char>(text[end]))) {
                ++end;
            }
            if (end >= pos + plen + 12) {
                push_range(ranges, pos, end, "api-key");
            }
            pos = end > pos ? end : pos + plen;
        }
    }

    // Bearer <token>.
    pos = 0;
    while (pos < text.size()) {
        if (ascii_ieq(text, pos, "bearer")) {
            size_t cursor = pos + 6;
            while (cursor < text.size() &&
                   std::isspace(static_cast<unsigned char>(text[cursor])) != 0) {
                ++cursor;
            }
            size_t end = cursor;
            while (end < text.size() && token_char(static_cast<unsigned char>(text[end]))) {
                ++end;
            }
            if (end >= cursor + 8) {
                push_range(ranges, pos, end, "bearer-token");
            }
            pos = end > pos ? end : pos + 6;
        } else {
            ++pos;
        }
    }

    // key = value / key: value assignments.
    const char * keys[] = {"password", "passwd", "secret", "api_key", "apikey",
                           "access_token", "auth_token", "token"};
    for (const char * key : keys) {
        const size_t klen = std::strlen(key);
        pos = 0;
        while (pos + klen <= text.size()) {
            if (!ascii_ieq(text, pos, key)) {
                ++pos;
                continue;
            }
            const bool left_ok = pos == 0 ||
                std::isalnum(static_cast<unsigned char>(text[pos - 1])) == 0;
            size_t cursor = pos + klen;
            if (!left_ok) {
                pos = cursor;
                continue;
            }
            while (cursor < text.size() &&
                   (std::isspace(static_cast<unsigned char>(text[cursor])) != 0 ||
                    text[cursor] == '"' || text[cursor] == '\'')) {
                ++cursor;
            }
            if (cursor >= text.size() ||
                (text[cursor] != '=' && text[cursor] != ':')) {
                pos = cursor;
                continue;
            }
            ++cursor;
            while (cursor < text.size() &&
                   (std::isspace(static_cast<unsigned char>(text[cursor])) != 0 ||
                    text[cursor] == '"' || text[cursor] == '\'')) {
                ++cursor;
            }
            size_t end = cursor;
            while (end < text.size() &&
                   std::isspace(static_cast<unsigned char>(text[end])) == 0 &&
                   text[end] != '"' && text[end] != '\'' && text[end] != ',' &&
                   text[end] != ';' && text[end] != '}') {
                ++end;
            }
            if (end >= cursor + 4) {
                push_range(ranges, cursor, end, "credential");
            }
            pos = end > pos ? end : cursor;
        }
    }

    std::sort(ranges.begin(), ranges.end(),
              [](const SecretRange & a, const SecretRange & b) {
                  if (a.begin != b.begin) {
                      return a.begin < b.begin;
                  }
                  return a.end < b.end;
              });
    std::vector<SecretRange> merged;
    for (const SecretRange & range : ranges) {
        if (!merged.empty() && range.begin <= merged.back().end) {
            if (range.end > merged.back().end) {
                merged.back().end = range.end;
            }
        } else {
            merged.push_back(range);
        }
    }
    return merged;
}

std::string apply_redactions(const std::string & text,
                             const std::vector<SecretRange> & ranges,
                             uint32_t * out_count) {
    if (ranges.empty()) {
        return text;
    }
    std::string out;
    out.reserve(text.size());
    size_t cursor = 0;
    uint32_t count = 0;
    for (const SecretRange & range : ranges) {
        if (range.begin < cursor || range.begin > text.size()) {
            continue;
        }
        out.append(text, cursor, range.begin - cursor);
        out += "[REDACTED:";
        out += range.kind;
        out.push_back(']');
        cursor = std::min(range.end, text.size());
        ++count;
    }
    if (cursor < text.size()) {
        out.append(text, cursor, std::string::npos);
    }
    if (out_count != nullptr) {
        *out_count += count;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Compression
// ---------------------------------------------------------------------------

std::string build_compressed(const std::string & text, size_t keep_bytes) {
    static const char * ellipsis = "\xe2\x80\xa6";
    if (keep_bytes == 0) {
        return std::string();
    }
    if (keep_bytes >= text.size()) {
        return text;
    }
    const size_t dropped = text.size() - keep_bytes;
    std::string marker = ellipsis;
    marker += "[compressed:";
    marker += std::to_string(dropped);
    marker += "B]";
    marker += ellipsis;
    if (marker.size() >= keep_bytes) {
        const std::string simple = "[...]";
        if (simple.size() >= keep_bytes) {
            return std::string();
        }
        return text.substr(0, utf8_floor(text, keep_bytes - simple.size())) + simple;
    }
    const size_t content = keep_bytes - marker.size();
    size_t head = (content * 2) / 3;
    size_t tail = content - head;
    head = utf8_floor(text, head);
    size_t tail_start = utf8_ceil(text, text.size() - tail);
    if (tail_start > text.size()) {
        tail_start = text.size();
    }
    tail = text.size() - tail_start;
    if (head + tail > text.size()) {
        tail = text.size() - head;
        tail_start = text.size() - tail;
    }
    return text.substr(0, head) + marker + text.substr(tail_start);
}

std::string compress_text(const std::string & text, uint64_t max_tokens,
                          uint32_t bytes_per_token) {
    if (max_tokens == 0) {
        return std::string();
    }
    uint64_t allowed = max_tokens * static_cast<uint64_t>(bytes_per_token);
    if (allowed >= text.size()) {
        return text;
    }
    size_t keep = static_cast<size_t>(std::min<uint64_t>(allowed, text.size()));
    while (keep > 0) {
        std::string candidate = build_compressed(text, keep);
        if (!candidate.empty() &&
            estimate_tokens(candidate, bytes_per_token) <= max_tokens) {
            return candidate;
        }
        keep = (keep > 8) ? keep - 8 : 0;
    }
    return std::string();
}

// ---------------------------------------------------------------------------
// Basin detection
// ---------------------------------------------------------------------------

struct BasinSignals {
    bool exact_echo = false;
    double ngram_overlap = 0.0;
    double entropy_bits = 0.0;
    uint32_t longest_repeat = 0;
    bool low_entropy = false;
};

BasinSignals measure_basin(const std::string & context, const std::string & query,
                           const CompileConfig & config) {
    BasinSignals signals;
    const std::vector<std::string> context_tokens = split_words(context, true);
    const std::vector<std::string> query_tokens = split_words(query, true);
    const std::string norm_query = normalize_ws_lower(query);
    const std::string norm_context = normalize_ws_lower(context);

    signals.exact_echo = norm_query.size() >= 8 &&
        norm_context.find(norm_query) != std::string::npos;
    signals.ngram_overlap = ngram_overlap(query_tokens, context_tokens,
                                         config.basin_ngram);
    signals.entropy_bits = token_entropy(context_tokens);
    signals.longest_repeat = longest_adjacent_repeat(context_tokens);
    signals.low_entropy = context_tokens.size() >= config.basin_min_tokens &&
        signals.entropy_bits < config.basin_entropy_threshold &&
        signals.longest_repeat >= 8;
    return signals;
}

BasinKind classify_basin(const BasinSignals & signals, const CompileConfig & config) {
    uint32_t kinds = 0;
    if (signals.exact_echo) {
        kinds |= 1u;
    }
    if (signals.ngram_overlap >= config.basin_overlap_threshold) {
        kinds |= 2u;
    }
    if (signals.low_entropy) {
        kinds |= 4u;
    }
    switch (kinds) {
        case 0: return BasinKind::None;
        case 1: return BasinKind::ExactEcho;
        case 2: return BasinKind::NgramEcho;
        case 4: return BasinKind::LowEntropyRepetition;
        default: return BasinKind::Mixed;
    }
}

BasinVerdict make_verdict(const BasinSignals & signals, const CompileConfig & config) {
    BasinVerdict verdict;
    verdict.kind = classify_basin(signals, config);
    verdict.ngram_overlap = signals.ngram_overlap;
    verdict.entropy_bits = signals.entropy_bits;
    verdict.longest_repeat = signals.longest_repeat;
    verdict.exact_echo = signals.exact_echo;
    return verdict;
}

std::string join_texts(const std::vector<std::string> & texts) {
    std::string joined;
    for (size_t i = 0; i < texts.size(); ++i) {
        if (i != 0) {
            joined.push_back('\n');
        }
        joined += texts[i];
    }
    return joined;
}

// ---------------------------------------------------------------------------
// Spill ids
// ---------------------------------------------------------------------------

std::string make_spill_id(const Span & span) {
    std::string seed = span.id;
    seed.push_back('|');
    seed += std::to_string(span.seq);
    seed.push_back('|');
    seed += sha256_hex(span.text);
    return "spill-" + sha256_hex(seed).substr(0, 24);
}

} // namespace

// ---------------------------------------------------------------------------
// Public status / names
// ---------------------------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::EmptyInput: return "EmptyInput";
        case Status::InvalidSpan: return "InvalidSpan";
        case Status::BudgetImpossible: return "BudgetImpossible";
        case Status::MissingAnchor: return "MissingAnchor";
        case Status::Tampered: return "Tampered";
        case Status::BasinTrapped: return "BasinTrapped";
        case Status::SpillIndexFull: return "SpillIndexFull";
        case Status::SecretQuarantined: return "SecretQuarantined";
        case Status::Malformed: return "Malformed";
        case Status::NotFound: return "NotFound";
    }
    return "Malformed";
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::EmptyInput: return "NODATA:empty-input";
        case Status::InvalidSpan: return "RED:invalid-span";
        case Status::BudgetImpossible: return "NODATA:impossible-budget";
        case Status::MissingAnchor: return "NODATA:missing-anchor";
        case Status::Tampered: return "RED:tampered-span";
        case Status::BasinTrapped: return "NODATA:prompt-basin-unresolved";
        case Status::SpillIndexFull: return "NODATA:spill-index-full";
        case Status::SecretQuarantined: return "NODATA:secret-quarantined";
        case Status::Malformed: return "RED:malformed-request";
        case Status::NotFound: return "NODATA:spill-not-found";
    }
    return "NODATA:unknown";
}

bool status_ok(Status status) noexcept {
    return status == Status::Ok;
}

bool reason_is_nodata(Status status) noexcept {
    const std::string_view reason(status_reason(status));
    return reason.rfind("NODATA:", 0) == 0;
}

const char * zone_name(Zone zone) noexcept {
    switch (zone) {
        case Zone::System: return "System";
        case Zone::Anchor: return "Anchor";
        case Zone::Evidence: return "Evidence";
        case Zone::History: return "History";
        case Zone::Tool: return "Tool";
        case Zone::Query: return "Query";
        case Zone::Scratch: return "Scratch";
    }
    return "Invalid";
}

const char * tier_name(Tier tier) noexcept {
    switch (tier) {
        case Tier::Pinned: return "Pinned";
        case Tier::High: return "High";
        case Tier::Medium: return "Medium";
        case Tier::Low: return "Low";
        case Tier::Ephemeral: return "Ephemeral";
    }
    return "Invalid";
}

const char * role_name(Role role) noexcept {
    switch (role) {
        case Role::System: return "System";
        case Role::User: return "User";
        case Role::Assistant: return "Assistant";
        case Role::Tool: return "Tool";
        case Role::Evidence: return "Evidence";
    }
    return "Invalid";
}

const char * basin_kind_name(BasinKind kind) noexcept {
    switch (kind) {
        case BasinKind::None: return "None";
        case BasinKind::ExactEcho: return "ExactEcho";
        case BasinKind::NgramEcho: return "NgramEcho";
        case BasinKind::LowEntropyRepetition: return "LowEntropyRepetition";
        case BasinKind::Mixed: return "Mixed";
    }
    return "None";
}

uint64_t content_hash(const std::string & text) noexcept {
    return fnv1a(text.data(), text.size());
}

uint64_t estimate_tokens(const std::string & text, uint32_t bytes_per_token) noexcept {
    const uint64_t bpt = bytes_per_token == 0 ? 1u : bytes_per_token;
    const uint64_t bytes = static_cast<uint64_t>(text.size());
    if (bytes == 0) {
        return 0;
    }
    const uint64_t tokens = (bytes + bpt - 1) / bpt;
    return tokens == 0 ? 1 : tokens;
}

std::string redact_secrets(const std::string & text, uint32_t * out_count) {
    uint32_t count = 0;
    const std::string out = apply_redactions(text, scan_secrets(text), &count);
    if (out_count != nullptr) {
        *out_count = count;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Canonical JSON / receipt
// ---------------------------------------------------------------------------

std::string canonical_json(const CompileResult & result) {
    std::string out;
    out.reserve(1024);
    out += "{\"schema\":\"cyber_llama.context_compiler.v1\"";
    out += ",\"status\":";
    json_string(out, status_name(result.status));
    out += ",\"reason\":";
    json_string(out, result.reason);
    out += ",\"budget\":" + std::to_string(result.budget);
    out += ",\"reserved_output\":" + std::to_string(result.reserved_output);
    out += ",\"token_estimate\":" + std::to_string(result.token_estimate);
    out += ",\"redactions\":" + std::to_string(result.redactions);
    out += ",\"dropped_spans\":" + std::to_string(result.dropped_spans);
    out += ",\"compressed_spans\":" + std::to_string(result.compressed_spans);
    out += ",\"spilled_spans\":" + std::to_string(result.spilled_spans);
    out += ",\"query_sha256\":";
    json_string(out, result.query_sha256);
    out += ",\"compiled_sha256\":";
    json_string(out, sha256_hex(result.compiled_text));
    out += ",\"basin\":{\"kind\":";
    json_string(out, basin_kind_name(result.basin.kind));
    out += ",\"ngram_overlap\":" + fixed6(result.basin.ngram_overlap);
    out += ",\"entropy_bits\":" + fixed6(result.basin.entropy_bits);
    out += ",\"longest_repeat\":" + std::to_string(result.basin.longest_repeat);
    out += ",\"exact_echo\":";
    out += result.basin.exact_echo ? "true" : "false";
    out += ",\"escaped\":";
    out += result.basin.escaped ? "true" : "false";
    out += ",\"escape_rounds\":" + std::to_string(result.basin.escape_rounds);
    out += ",\"detail\":";
    json_string(out, result.basin.detail);
    out += "}";
    out += ",\"cache\":{\"prefix_sha256\":";
    json_string(out, result.cache.prefix_sha256);
    out += ",\"prefix_tokens\":" + std::to_string(result.cache.prefix_tokens);
    out += ",\"stable\":";
    out += result.cache.stable ? "true" : "false";
    out += ",\"hint\":";
    json_string(out, result.cache.hint);
    out += "}";
    out += ",\"selected\":[";
    for (size_t i = 0; i < result.selected.size(); ++i) {
        const SelectedSpan & span = result.selected[i];
        if (i != 0) {
            out.push_back(',');
        }
        out += "{\"id\":";
        json_string(out, span.id);
        out += ",\"role\":";
        json_string(out, role_name(span.role));
        out += ",\"zone\":";
        json_string(out, zone_name(span.zone));
        out += ",\"tier\":";
        json_string(out, tier_name(span.tier));
        out += ",\"seq\":" + std::to_string(span.seq);
        out += ",\"tokens\":" + std::to_string(span.tokens);
        out += ",\"original_tokens\":" + std::to_string(span.original_tokens);
        out += ",\"compressed\":";
        out += span.compressed ? "true" : "false";
        out += ",\"redacted\":";
        out += span.redacted ? "true" : "false";
        out += ",\"escaped\":";
        out += span.escaped ? "true" : "false";
        out += ",\"reason\":";
        json_string(out, span.reason);
        out += ",\"sha256\":";
        json_string(out, sha256_hex(span.text));
        out += "}";
    }
    out += "],\"spill\":[";
    for (size_t i = 0; i < result.spill.size(); ++i) {
        const SpillRecord & record = result.spill[i];
        if (i != 0) {
            out.push_back(',');
        }
        out += "{\"id\":";
        json_string(out, record.id);
        out += ",\"span_id\":";
        json_string(out, record.span_id);
        out += ",\"zone\":";
        json_string(out, zone_name(record.zone));
        out += ",\"tier\":";
        json_string(out, tier_name(record.tier));
        out += ",\"seq\":" + std::to_string(record.seq);
        out += ",\"tokens\":" + std::to_string(record.tokens);
        out += ",\"sha256\":";
        json_string(out, record.sha256);
        out += ",\"sensitive\":";
        out += record.sensitive ? "true" : "false";
        out += "}";
    }
    out += "],\"rewrites\":[";
    for (size_t i = 0; i < result.rewrite_notes.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        json_string(out, result.rewrite_notes[i]);
    }
    out += "]}";
    return out;
}

std::string receipt_sha256(const CompileResult & result) {
    return sha256_hex(canonical_json(result));
}

bool verify_receipt(const CompileResult & result) {
    if (result.receipt_sha256.size() != 64u) {
        return false;
    }
    return canonical_json(result) == result.canonical_json &&
           receipt_sha256(result) == result.receipt_sha256;
}

// ---------------------------------------------------------------------------
// Spill retrieval
// ---------------------------------------------------------------------------

Status retrieve_spill(const CompileResult & result, const std::string & spill_id,
                      bool allow_sensitive, std::string * out_text) {
    if (out_text != nullptr) {
        out_text->clear();
    }
    for (const SpillRecord & record : result.spill) {
        if (record.id != spill_id) {
            continue;
        }
        if (record.sensitive && !allow_sensitive) {
            return Status::SecretQuarantined;
        }
        if (out_text != nullptr) {
            *out_text = record.text;
        }
        return Status::Ok;
    }
    return Status::NotFound;
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

CompileResult compile(const CompileRequest & request) {
    CompileResult result;
    const CompileConfig & config = request.config;
    const uint32_t bpt = config.bytes_per_token == 0 ? 1u : config.bytes_per_token;
    result.budget = config.token_budget;
    result.reserved_output = config.reserve_output_tokens;
    result.query_sha256 = sha256_hex(request.query);

    auto finish = [&]() -> CompileResult {
        result.canonical_json = canonical_json(result);
        result.receipt_sha256 = receipt_sha256(result);
        return result;
    };
    auto fail = [&](Status status) -> CompileResult {
        result.status = status;
        result.reason = status_reason(status);
        return finish();
    };

    if (request.spans.empty() && request.query.empty()) {
        return fail(Status::EmptyInput);
    }
    if (config.token_budget == 0 ||
        config.reserve_output_tokens >= config.token_budget) {
        return fail(Status::BudgetImpossible);
    }
    if (request.spans.size() > config.max_spans) {
        return fail(Status::Malformed);
    }

    // Validate spans: ids, enums, size, integrity tags.
    std::set<std::string> ids;
    uint64_t total_bytes = 0;
    for (const Span & span : request.spans) {
        if (span.id.empty() || span.text.empty() || !ids.insert(span.id).second) {
            return fail(Status::InvalidSpan);
        }
        switch (span.zone) {
            case Zone::System: case Zone::Anchor: case Zone::Evidence:
            case Zone::History: case Zone::Tool: case Zone::Query:
            case Zone::Scratch: break;
            default: return fail(Status::InvalidSpan);
        }
        switch (span.tier) {
            case Tier::Pinned: case Tier::High: case Tier::Medium:
            case Tier::Low: case Tier::Ephemeral: break;
            default: return fail(Status::InvalidSpan);
        }
        switch (span.role) {
            case Role::System: case Role::User: case Role::Assistant:
            case Role::Tool: case Role::Evidence: break;
            default: return fail(Status::InvalidSpan);
        }
        total_bytes += static_cast<uint64_t>(span.text.size());
        if (total_bytes > config.max_total_bytes) {
            return fail(Status::Malformed);
        }
        if (span.expected_hash != 0 && span.expected_hash != content_hash(span.text)) {
            return fail(Status::Tampered);
        }
    }
    for (const Span & span : request.spans) {
        for (const std::string & ref : span.evidence_refs) {
            if (ids.find(ref) == ids.end()) {
                return fail(Status::MissingAnchor);
            }
        }
    }

    const size_t n = request.spans.size();
    std::vector<uint64_t> tokens(n, 0);
    for (size_t i = 0; i < n; ++i) {
        tokens[i] = estimate_tokens(request.spans[i].text, bpt);
    }
    const uint64_t effective_budget =
        static_cast<uint64_t>(config.token_budget) - config.reserve_output_tokens;

    auto is_anchor = [](const Span & span) {
        return span.pinned || span.tier == Tier::Pinned;
    };

    uint64_t anchor_tokens = 0;
    for (size_t i = 0; i < n; ++i) {
        if (is_anchor(request.spans[i])) {
            // One token of slack per span covers the joining separator.
            anchor_tokens += tokens[i] + 1;
        }
    }
    if (anchor_tokens > effective_budget) {
        return fail(Status::BudgetImpossible);
    }

    // Deterministic rank order: anchors, then tier, priority, seq, id.
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const Span & sa = request.spans[a];
        const Span & sb = request.spans[b];
        const bool aa = is_anchor(sa);
        const bool ab = is_anchor(sb);
        if (aa != ab) {
            return aa;
        }
        if (sa.tier != sb.tier) {
            return static_cast<uint32_t>(sa.tier) < static_cast<uint32_t>(sb.tier);
        }
        if (sa.priority != sb.priority) {
            return sa.priority > sb.priority;
        }
        if (sa.seq != sb.seq) {
            return sa.seq < sb.seq;
        }
        return sa.id < sb.id;
    });

    std::vector<char> chosen(n, 0);
    std::vector<char> compressed(n, 0);
    std::vector<std::string> compiled(n);
    uint64_t remaining = effective_budget - anchor_tokens;
    for (size_t index : order) {
        if (is_anchor(request.spans[index])) {
            chosen[index] = 1;
            compiled[index] = request.spans[index].text;
        }
    }
    for (size_t index : order) {
        if (chosen[index] != 0) {
            continue;
        }
        if (tokens[index] + 1 <= remaining) {
            chosen[index] = 1;
            compiled[index] = request.spans[index].text;
            remaining -= tokens[index] + 1;
        } else if (config.allow_compression && remaining >= config.min_span_tokens + 1) {
            const uint64_t target = remaining - 1;
            std::string candidate = compress_text(request.spans[index].text, target, bpt);
            if (!candidate.empty()) {
                const uint64_t used = estimate_tokens(candidate, bpt);
                if (used <= target) {
                    chosen[index] = 1;
                    compressed[index] = 1;
                    compiled[index] = std::move(candidate);
                    remaining -= used + 1;
                }
            }
        }
    }

    // Everything that did not fit is spilled (lossless) or, for ephemeral
    // scratch, explicitly dropped and counted.
    size_t spill_candidates = 0;
    for (size_t i = 0; i < n; ++i) {
        if (chosen[i] == 0 && request.spans[i].tier != Tier::Ephemeral) {
            ++spill_candidates;
        }
    }
    if (spill_candidates > config.max_spill_entries) {
        return fail(Status::SpillIndexFull);
    }
    for (size_t i = 0; i < n; ++i) {
        if (chosen[i] != 0) {
            continue;
        }
        if (request.spans[i].tier == Tier::Ephemeral) {
            ++result.dropped_spans;
            continue;
        }
        SpillRecord record;
        record.id = make_spill_id(request.spans[i]);
        record.span_id = request.spans[i].id;
        record.zone = request.spans[i].zone;
        record.tier = request.spans[i].tier;
        record.seq = request.spans[i].seq;
        record.text = request.spans[i].text;
        record.tokens = tokens[i];
        record.sha256 = sha256_hex(record.text);
        record.sensitive = !scan_secrets(record.text).empty();
        result.spill.push_back(std::move(record));
    }
    std::sort(result.spill.begin(), result.spill.end(),
              [](const SpillRecord & a, const SpillRecord & b) {
                  if (a.seq != b.seq) {
                      return a.seq < b.seq;
                  }
                  return a.span_id < b.span_id;
              });
    result.spilled_spans = static_cast<uint32_t>(result.spill.size());

    // Selected metadata, stable order (seq, id).
    std::vector<size_t> selected_indices;
    for (size_t i = 0; i < n; ++i) {
        if (chosen[i] != 0) {
            selected_indices.push_back(i);
        }
    }
    std::sort(selected_indices.begin(), selected_indices.end(),
              [&](size_t a, size_t b) {
                  if (request.spans[a].seq != request.spans[b].seq) {
                      return request.spans[a].seq < request.spans[b].seq;
                  }
                  return request.spans[a].id < request.spans[b].id;
              });
    for (size_t index : selected_indices) {
        const Span & span = request.spans[index];
        SelectedSpan out;
        out.id = span.id;
        out.role = span.role;
        out.zone = span.zone;
        out.tier = span.tier;
        out.seq = span.seq;
        out.text = compiled[index];
        out.tokens = estimate_tokens(out.text, bpt);
        out.original_tokens = tokens[index];
        out.compressed = compressed[index] != 0;
        out.reason = is_anchor(span) ? "anchor"
                   : (compressed[index] != 0 ? "compressed-to-budget" : "fits-budget");
        if (out.compressed) {
            ++result.compressed_spans;
        }
        result.selected.push_back(std::move(out));
    }

    // Prompt-basin detection and bounded escape. Anchors are immutable.
    auto context_text = [&]() {
        std::vector<std::string> texts;
        for (const SelectedSpan & span : result.selected) {
            texts.push_back(span.text);
        }
        return join_texts(texts);
    };

    BasinSignals signals = measure_basin(context_text(), request.query, config);
    BasinVerdict verdict = make_verdict(signals, config);
    bool escaped = verdict.kind == BasinKind::None;
    uint32_t rounds = 0;
    std::set<std::string> escaped_ids;
    while (!escaped && rounds < config.basin_max_escape_rounds) {
        ++rounds;
        bool changed = false;
        if (signals.exact_echo && !request.query.empty()) {
            for (SelectedSpan & span : result.selected) {
                if (span.tier == Tier::Pinned || span.reason == "anchor") {
                    continue;
                }
                const size_t removed = replace_all(span.text, request.query,
                                                   "[echo-removed]");
                if (removed != 0) {
                    changed = true;
                    escaped_ids.insert(span.id);
                    result.rewrite_notes.push_back(
                        "echo-removed:" + span.id + ":" + std::to_string(removed));
                }
            }
        }
        for (SelectedSpan & span : result.selected) {
            if (span.tier == Tier::Pinned || span.reason == "anchor") {
                continue;
            }
            if (dedupe_lines(span.text)) {
                changed = true;
                escaped_ids.insert(span.id);
                result.rewrite_notes.push_back("dedupe-lines:" + span.id);
            }
            if (collapse_word_runs(span.text)) {
                changed = true;
                escaped_ids.insert(span.id);
                result.rewrite_notes.push_back("collapse-repeat:" + span.id);
            }
        }
        const BasinSignals next = measure_basin(context_text(), request.query, config);
        const bool progress = next.ngram_overlap < signals.ngram_overlap - 1e-9 ||
            next.longest_repeat < signals.longest_repeat ||
            (signals.exact_echo && !next.exact_echo) ||
            (signals.low_entropy && !next.low_entropy);
        signals = next;
        verdict = make_verdict(signals, config);
        if (verdict.kind == BasinKind::None) {
            escaped = true;
            break;
        }
        if (!changed || !progress) {
            break;
        }
    }
    verdict.escape_rounds = rounds;
    verdict.escaped = escaped;
    verdict.detail = escaped ? "clean" : "unresolved-after-bounded-escape";
    result.basin = verdict;

    if (!escaped && verdict.kind != BasinKind::None) {
        // Typed refusal: keep the diagnostic metadata and spill, emit nothing.
        result.status = Status::BasinTrapped;
        result.reason = status_reason(Status::BasinTrapped);
        result.compiled_text.clear();
        result.token_estimate = 0;
        return finish();
    }
    for (SelectedSpan & span : result.selected) {
        span.escaped = escaped_ids.count(span.id) != 0;
    }

    // Secret redaction on everything emitted; spill keeps the raw text behind
    // an explicit retrieval gate.
    uint32_t redactions = 0;
    for (SelectedSpan & span : result.selected) {
        uint32_t count = 0;
        const std::string redacted = apply_redactions(span.text, scan_secrets(span.text),
                                                     &count);
        if (count != 0) {
            span.text = redacted;
            span.redacted = true;
            redactions += count;
        }
    }
    result.redactions = redactions;

    // Escape/redaction changed text lengths: refresh per-span token counts.
    for (SelectedSpan & span : result.selected) {
        span.tokens = estimate_tokens(span.text, bpt);
    }

    // Prompt layout: stable spans first (maximal reusable prefix), then the
    // remaining spans, each group in seq order.
    std::vector<SelectedSpan> stable;
    std::vector<SelectedSpan> volatile_spans;
    for (const SelectedSpan & span : result.selected) {
        const bool is_stable = span.tier == Tier::Pinned || span.zone == Zone::System ||
                               span.zone == Zone::Anchor;
        (is_stable ? stable : volatile_spans).push_back(span);
    }
    std::vector<std::string> texts;
    uint64_t prefix_tokens = 0;
    for (const SelectedSpan & span : stable) {
        texts.push_back(span.text);
        prefix_tokens += span.tokens;
    }
    for (const SelectedSpan & span : volatile_spans) {
        texts.push_back(span.text);
    }
    result.compiled_text = join_texts(texts);
    result.token_estimate = estimate_tokens(result.compiled_text, bpt);

    if (result.token_estimate > effective_budget) {
        result.status = Status::BudgetImpossible;
        result.reason = status_reason(Status::BudgetImpossible);
        result.compiled_text.clear();
        result.token_estimate = 0;
        return finish();
    }

    std::vector<std::string> stable_texts;
    for (const SelectedSpan & span : stable) {
        stable_texts.push_back(span.text);
    }
    result.cache.prefix_sha256 = stable.empty() ? std::string()
                                              : sha256_hex(join_texts(stable_texts));
    result.cache.prefix_tokens = prefix_tokens;
    result.cache.stable = !stable.empty();
    result.cache.hint = result.cache.stable
        ? "kv-prefix:" + result.cache.prefix_sha256 + ":tokens=" +
              std::to_string(result.cache.prefix_tokens)
        : std::string("kv-prefix:unstable");

    result.status = Status::Ok;
    result.reason = status_reason(Status::Ok);
    return finish();
}

// ---------------------------------------------------------------------------
// Matched control: naive hard truncation
// ---------------------------------------------------------------------------

TruncationControl naive_truncate(const CompileRequest & request) {
    TruncationControl control;
    const CompileConfig & config = request.config;
    const uint32_t bpt = config.bytes_per_token == 0 ? 1u : config.bytes_per_token;
    if (config.token_budget == 0 || config.reserve_output_tokens >= config.token_budget) {
        return control;
    }
    const uint64_t effective =
        static_cast<uint64_t>(config.token_budget) - config.reserve_output_tokens;

    std::vector<size_t> order(request.spans.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (request.spans[a].seq != request.spans[b].seq) {
            return request.spans[a].seq < request.spans[b].seq;
        }
        return request.spans[a].id < request.spans[b].id;
    });

    bool stopped = false;
    for (size_t index : order) {
        if (stopped) {
            break;
        }
        const Span & span = request.spans[index];
        std::string candidate = control.text;
        if (!candidate.empty()) {
            candidate.push_back('\n');
        }
        candidate += span.text;
        if (estimate_tokens(candidate, bpt) <= effective) {
            control.text = std::move(candidate);
            ++control.spans_kept;
            if (span.pinned || span.tier == Tier::Pinned) {
                control.pinned_evidence_retained = true;
            }
            continue;
        }
        // Hard truncation: fill the remaining bytes and stop.
        const uint64_t allowed_bytes = effective * static_cast<uint64_t>(bpt);
        if (allowed_bytes > control.text.size()) {
            std::string prefix = control.text;
            if (!prefix.empty()) {
                prefix.push_back('\n');
            }
            const size_t room = static_cast<size_t>(allowed_bytes - prefix.size());
            const size_t take = std::min(room, span.text.size());
            prefix += span.text.substr(0, utf8_floor(span.text, take));
            control.text = std::move(prefix);
        }
        stopped = true;
    }
    control.tokens = estimate_tokens(control.text, bpt);
    return control;
}

} // namespace context_compiler
} // namespace cyber_llama
