#include "cyber_llama/distill_loader.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <istream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <utility>

namespace cyber_llama {
namespace curriculum {

namespace {

// -----------------------------------------------------------------------------
// Small deterministic helpers
// -----------------------------------------------------------------------------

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
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr32(uint32_t value, uint32_t bits) noexcept {
    return (value >> bits) | (value << (32u - bits));
}

class Sha256 {
public:
    Sha256()
        : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u} {}

    void update(const void * data, std::size_t len) noexcept {
        const uint8_t * bytes = static_cast<const uint8_t *>(data);
        total_bits_ += static_cast<uint64_t>(len) * 8u;
        std::size_t i = 0;
        if (buffer_len_ != 0) {
            while (i < len && buffer_len_ < 64) {
                buffer_[buffer_len_++] = bytes[i++];
            }
            if (buffer_len_ == 64) {
                transform(buffer_);
                buffer_len_ = 0;
            }
        }
        while (i + 64 <= len) {
            transform(bytes + i);
            i += 64;
        }
        while (i < len) {
            buffer_[buffer_len_++] = bytes[i++];
        }
    }

    std::string finish_hex() noexcept {
        const uint64_t bits = total_bits_;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56) {
            while (buffer_len_ < 64) {
                buffer_[buffer_len_++] = 0;
            }
            transform(buffer_);
            buffer_len_ = 0;
        }
        while (buffer_len_ < 56) {
            buffer_[buffer_len_++] = 0;
        }
        for (int shift = 56; shift >= 0; shift -= 8) {
            buffer_[buffer_len_++] = static_cast<uint8_t>((bits >> shift) & 0xffu);
        }
        transform(buffer_);
        static const char * hex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(hex[(h_[static_cast<std::size_t>(i)] >> shift) & 0xfu]);
            }
        }
        return out;
    }

private:
    void transform(const uint8_t * block) noexcept {
        uint32_t w[64];
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24u) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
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
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8];
    uint64_t total_bits_ = 0;
    uint8_t buffer_[64] = {};
    std::size_t buffer_len_ = 0;
};

int hex_value(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

void append_json_string(std::string & out, std::string_view value) {
    static const char * hex = "0123456789abcdef";
    out.push_back('"');
    for (char raw : value) {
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
                out += "\\u00";
                out.push_back(hex[c >> 4u]);
                out.push_back(hex[c & 0x0fu]);
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out.push_back('"');
}

void append_u64(std::string & out, uint64_t value) {
    out += std::to_string(value);
}

void append_bool(std::string & out, bool value) {
    out += value ? "true" : "false";
}

bool is_identifier(std::string_view value, std::size_t max_len, bool allow_slash) noexcept {
    if (value.empty() || value.size() > max_len) return false;
    for (char c : value) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' ||
                        c == ':' || c == '-' || (allow_slash && c == '/');
        if (!ok) return false;
    }
    return true;
}

bool is_split_name(std::string_view value) noexcept {
    if (value.empty() || value.size() > 32) return false;
    if (!(value.front() >= 'a' && value.front() <= 'z')) return false;
    for (char c : value) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool is_reason_token(std::string_view value) noexcept {
    if (value.empty() || value.size() > 128) return false;
    for (char c : value) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool is_provenance_reason(std::string_view value) noexcept {
    if (value.empty() || value.size() > 128) return false;
    for (char c : value) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' ||
                        c == ':' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool is_license_id(std::string_view value) noexcept {
    if (value.empty() || value.size() > 128) return false;
    for (char c : value) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' ||
                        c == ':' || c == '+' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool prefixed_run(std::string_view value, std::string_view prefix,
                  std::size_t min_run, std::string_view alphabet) noexcept {
    std::size_t pos = 0;
    while ((pos = value.find(prefix, pos)) != std::string_view::npos) {
        std::size_t i = pos + prefix.size();
        std::size_t run = 0;
        while (i < value.size() && alphabet.find(value[i]) != std::string_view::npos) {
            ++i;
            ++run;
        }
        if (run >= min_run) return true;
        pos += prefix.size();
    }
    return false;
}

bool assigned_secret(std::string_view value, std::string_view key) noexcept {
    std::size_t pos = 0;
    while ((pos = value.find(key, pos)) != std::string_view::npos) {
        std::size_t i = pos + key.size();
        std::size_t run = 0;
        while (i < value.size() && value[i] != ' ' && value[i] != '\t' &&
               value[i] != '\n' && value[i] != '\r') {
            ++i;
            ++run;
        }
        if (run >= 8) return true;
        pos += key.size();
    }
    return false;
}

bool scan_secret(std::string_view value, std::string & rule) {
    if (value.find("-----BEGIN ") != std::string_view::npos) {
        rule = "pem-private-key";
        return true;
    }
    static const char * lower_alphabet = "abcdefghijklmnopqrstuvwxyz0123456789";
    static const char * upper_alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    if (prefixed_run(value, "sk-", 16, lower_alphabet)) { rule = "openai-key"; return true; }
    if (prefixed_run(value, "AKIA", 12, upper_alphabet)) { rule = "aws-access-key"; return true; }
    if (prefixed_run(value, "ghp_", 16, lower_alphabet)) { rule = "github-token"; return true; }
    if (prefixed_run(value, "xoxb-", 12, lower_alphabet)) { rule = "slack-token"; return true; }
    if (assigned_secret(value, "api_key=") || assigned_secret(value, "apikey=") ||
        assigned_secret(value, "secret=") || assigned_secret(value, "password=") ||
        assigned_secret(value, "access_token=")) {
        rule = "credential-assignment";
        return true;
    }
    return false;
}

std::string chain_seed(const std::string & domain) {
    return sha256_hex(domain);
}

std::string chain_add(const std::string & previous, std::string_view value) {
    std::string buffer;
    buffer.reserve(previous.size() + 1 + value.size());
    buffer.append(previous);
    buffer.push_back('\n');
    buffer.append(value.data(), value.size());
    return sha256_hex(buffer);
}

// -----------------------------------------------------------------------------
// Strict JSON parser (objects, arrays, strings, integers, bool, null)
// -----------------------------------------------------------------------------

struct JsonValue {
    enum class Type { Null, Bool, Int, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    int64_t integer = 0;
    std::string string;
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> object;

    const JsonValue * find(std::string_view key) const noexcept {
        for (const auto & entry : object) {
            if (std::string_view(entry.first) == key) return &entry.second;
        }
        return nullptr;
    }
};

class JsonParser {
public:
    JsonParser(std::string_view input, const JsonLimits & limits, std::string & err)
        : input_(input), limits_(limits), err_(err) {}

    bool parse_root(JsonValue & out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        if (pos_ != input_.size()) return fail("json-trailing-bytes");
        return true;
    }

private:
    bool fail(const char * reason) {
        if (err_.empty()) err_ = reason;
        return false;
    }

    void skip_ws() noexcept {
        while (pos_ < input_.size()) {
            const char c = input_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue & out, std::size_t depth) {
        skip_ws();
        if (pos_ >= input_.size()) return fail("malformed-json");
        const char c = input_[pos_];
        switch (c) {
        case '{': return parse_object(out, depth);
        case '[': return parse_array(out, depth);
        case '"':
            out.type = JsonValue::Type::String;
            return parse_string(out.string);
        case 't':
            if (input_.substr(pos_, 4) != "true") return fail("malformed-json");
            pos_ += 4;
            out.type = JsonValue::Type::Bool;
            out.boolean = true;
            return true;
        case 'f':
            if (input_.substr(pos_, 5) != "false") return fail("malformed-json");
            pos_ += 5;
            out.type = JsonValue::Type::Bool;
            out.boolean = false;
            return true;
        case 'n':
            if (input_.substr(pos_, 4) != "null") return fail("malformed-json");
            pos_ += 4;
            out.type = JsonValue::Type::Null;
            return true;
        default:
            if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
            return fail("malformed-json");
        }
    }

    bool parse_object(JsonValue & out, std::size_t depth) {
        if (depth > limits_.max_depth) return fail("json-depth-exceeded");
        ++pos_; // '{'
        out.type = JsonValue::Type::Object;
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (pos_ >= input_.size() || input_[pos_] != '"') return fail("malformed-json");
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos_ >= input_.size() || input_[pos_] != ':') return fail("malformed-json");
            ++pos_;
            JsonValue child;
            if (!parse_value(child, depth + 1)) return false;
            for (const auto & entry : out.object) {
                if (entry.first == key) return fail("json-duplicate-key");
            }
            out.object.emplace_back(std::move(key), std::move(child));
            skip_ws();
            if (pos_ < input_.size() && input_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < input_.size() && input_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return fail("malformed-json");
        }
    }

    bool parse_array(JsonValue & out, std::size_t depth) {
        if (depth > limits_.max_depth) return fail("json-depth-exceeded");
        ++pos_; // '['
        out.type = JsonValue::Type::Array;
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            JsonValue child;
            if (!parse_value(child, depth + 1)) return false;
            out.array.push_back(std::move(child));
            skip_ws();
            if (pos_ < input_.size() && input_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < input_.size() && input_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return fail("malformed-json");
        }
    }

    bool parse_string(std::string & out) {
        if (pos_ >= input_.size() || input_[pos_] != '"') return fail("malformed-json");
        ++pos_;
        out.clear();
        while (pos_ < input_.size()) {
            const unsigned char c = static_cast<unsigned char>(input_[pos_]);
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (c == '\\') {
                ++pos_;
                if (pos_ >= input_.size()) return fail("json-invalid-escape");
                const char esc = input_[pos_++];
                switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xd800u && cp <= 0xdbffu) {
                        if (pos_ + 1 >= input_.size() || input_[pos_] != '\\' ||
                            input_[pos_ + 1] != 'u') {
                            return fail("json-invalid-surrogate");
                        }
                        pos_ += 2;
                        uint32_t low = 0;
                        if (!parse_hex4(low)) return false;
                        if (low < 0xdc00u || low > 0xdfffu) return fail("json-invalid-surrogate");
                        cp = 0x10000u + ((cp - 0xd800u) << 10u) + (low - 0xdc00u);
                    } else if (cp >= 0xdc00u && cp <= 0xdfffu) {
                        return fail("json-invalid-surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return fail("json-invalid-escape");
                }
            } else if (c < 0x20u) {
                return fail("json-control-character");
            } else {
                out.push_back(static_cast<char>(c));
                ++pos_;
            }
            if (out.size() > limits_.max_string_bytes) return fail("json-string-too-long");
        }
        return fail("malformed-json");
    }

    bool parse_hex4(uint32_t & out) {
        if (pos_ + 4 > input_.size()) return fail("json-invalid-escape");
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const int digit = hex_value(input_[pos_++]);
            if (digit < 0) return fail("json-invalid-escape");
            value = (value << 4u) | static_cast<uint32_t>(digit);
        }
        out = value;
        return true;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7ffu) {
            out.push_back(static_cast<char>(0xc0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else if (cp <= 0xffffu) {
            out.push_back(static_cast<char>(0xe0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else {
            out.push_back(static_cast<char>(0xf0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        }
    }

    bool parse_number(JsonValue & out) {
        const std::size_t start = pos_;
        if (input_[pos_] == '-') ++pos_;
        if (pos_ >= input_.size()) return fail("malformed-json");
        if (input_[pos_] == '0') {
            ++pos_;
        } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
        } else {
            return fail("malformed-json");
        }
        if (pos_ < input_.size() &&
            (input_[pos_] == '.' || input_[pos_] == 'e' || input_[pos_] == 'E')) {
            return fail("json-unsupported-number");
        }
        const std::string text(input_.substr(start, pos_ - start));
        errno = 0;
        char * end = nullptr;
        const long long value = std::strtoll(text.c_str(), &end, 10);
        if (errno == ERANGE || end == nullptr || *end != '\0') return fail("json-integer-range");
        out.type = JsonValue::Type::Int;
        out.integer = static_cast<int64_t>(value);
        return true;
    }

    std::string_view input_;
    const JsonLimits & limits_;
    std::string & err_;
    std::size_t pos_ = 0;
};

bool parse_json(std::string_view bytes, const JsonLimits & limits, JsonValue & out,
                std::string & err) {
    if (bytes.size() > limits.max_bytes) {
        err = "json-too-large";
        return false;
    }
    JsonParser parser(bytes, limits, err);
    return parser.parse_root(out);
}

// -----------------------------------------------------------------------------
// JSON schema helpers
// -----------------------------------------------------------------------------

bool exact_fields(const JsonValue & object,
                  std::initializer_list<std::string_view> names,
                  std::string & err) {
    for (const auto & entry : object.object) {
        bool known = false;
        for (std::string_view name : names) {
            if (std::string_view(entry.first) == name) {
                known = true;
                break;
            }
        }
        if (!known) {
            err = "unknown field '" + entry.first + "'";
            return false;
        }
    }
    for (std::string_view name : names) {
        if (object.find(name) == nullptr) {
            err = "missing field '" + std::string(name) + "'";
            return false;
        }
    }
    return true;
}

bool read_string(const JsonValue & object, const char * key, std::string & out,
                 std::string & err) {
    const JsonValue * field = object.find(key);
    if (field == nullptr || field->type != JsonValue::Type::String) {
        err = std::string("field '") + key + "' must be a string";
        return false;
    }
    out = field->string;
    return true;
}

bool read_uint(const JsonValue & object, const char * key, uint64_t & out,
               std::string & err) {
    const JsonValue * field = object.find(key);
    if (field == nullptr || field->type != JsonValue::Type::Int || field->integer < 0) {
        err = std::string("field '") + key + "' must be a non-negative integer";
        return false;
    }
    out = static_cast<uint64_t>(field->integer);
    return true;
}

bool read_bool(const JsonValue & object, const char * key, bool & out,
               std::string & err) {
    const JsonValue * field = object.find(key);
    if (field == nullptr || field->type != JsonValue::Type::Bool) {
        err = std::string("field '") + key + "' must be a boolean";
        return false;
    }
    out = field->boolean;
    return true;
}

bool read_string_array(const JsonValue & object, const char * key,
                       std::vector<std::string> & out, std::string & err) {
    const JsonValue * field = object.find(key);
    if (field == nullptr || field->type != JsonValue::Type::Array) {
        err = std::string("field '") + key + "' must be an array";
        return false;
    }
    out.clear();
    for (const JsonValue & item : field->array) {
        if (item.type != JsonValue::Type::String) {
            err = std::string("field '") + key + "' must contain only strings";
            return false;
        }
        out.push_back(item.string);
    }
    return true;
}

std::string reason_of(const StatusToken & token) {
    if (token.token.compare(0, 4, "RED:") == 0) return token.token.substr(4);
    if (token.token.compare(0, 7, "NODATA:") == 0) return token.token.substr(7);
    return "unspecified";
}

StatusToken with_line(const StatusToken & token, uint64_t line) {
    std::string detail = token.detail;
    if (!detail.empty()) detail = "line " + std::to_string(line) + ": " + detail;
    else detail = "line " + std::to_string(line);
    if (token.status == Status::Rejected) return red_token(reason_of(token), detail);
    if (token.status == Status::NoData) return nodata_token(reason_of(token), detail);
    return token;
}

// -----------------------------------------------------------------------------
// Record parsing and validation
// -----------------------------------------------------------------------------

StatusToken record_from_json(const JsonValue & root, Record & out) {
    if (root.type != JsonValue::Type::Object) {
        return red_token("record-schema", "record is not a JSON object");
    }
    std::string err;
    if (!exact_fields(root,
                      {"schema", "record_id", "source_id", "group", "family", "split",
                       "difficulty", "prompt_tokens", "response_tokens", "license_id",
                       "rights_basis", "provenance_sha256", "tags", "content_sha256"},
                      err)) {
        return red_token("record-schema", err);
    }
    if (!read_string(root, "schema", out.schema, err) ||
        !read_string(root, "record_id", out.record_id, err) ||
        !read_string(root, "source_id", out.source_id, err) ||
        !read_string(root, "group", out.group, err) ||
        !read_string(root, "family", out.family, err) ||
        !read_string(root, "split", out.split, err) ||
        !read_string(root, "license_id", out.license_id, err) ||
        !read_string(root, "rights_basis", out.rights_basis, err) ||
        !read_string(root, "provenance_sha256", out.provenance_sha256, err) ||
        !read_string(root, "content_sha256", out.content_sha256, err) ||
        !read_string_array(root, "tags", out.tags, err)) {
        return red_token("record-schema", err);
    }
    uint64_t difficulty = 0;
    if (!read_uint(root, "difficulty", difficulty, err) ||
        !read_uint(root, "prompt_tokens", out.prompt_tokens, err) ||
        !read_uint(root, "response_tokens", out.response_tokens, err)) {
        return red_token("record-schema", err);
    }
    if (difficulty > 100u) return red_token("record-schema", "difficulty out of range");
    out.difficulty = static_cast<uint32_t>(difficulty);
    return ok_token("record");
}

bool split_allowed(const LoadOptions & options, const std::string & split) {
    for (const std::string & allowed : options.allowed_splits) {
        if (allowed == split) return true;
    }
    return false;
}

StatusToken validate_record_fields(const Record & record, const LoadOptions & options) {
    if (record.schema != record_schema()) {
        return red_token("record-schema", "unexpected record schema");
    }
    if (!is_identifier(record.record_id, 128, false)) {
        return red_token("record-schema", "invalid record_id");
    }
    if (!is_identifier(record.source_id, 256, true)) {
        return red_token("record-schema", "invalid source_id");
    }
    if (!is_identifier(record.group, 256, true)) {
        return red_token("record-schema", "invalid group");
    }
    if (!is_identifier(record.family, 64, false)) {
        return red_token("record-schema", "invalid family");
    }
    if (!is_split_name(record.split)) {
        return red_token("record-schema", "invalid split");
    }
    if (!split_allowed(options, record.split)) {
        return red_token("split-unlisted", "split is not allowed by the loader");
    }
    if (!is_license_id(record.license_id)) {
        return red_token("record-schema", "invalid license_id");
    }
    RightsBasis basis = RightsBasis::Unknown;
    if (!parse_rights_basis(record.rights_basis, basis)) {
        return red_token("record-schema", "unknown rights_basis");
    }
    if (!rights_exportable(basis)) {
        return red_token("rights-denied", "record rights basis is not exportable");
    }
    if (record.token_count() == 0) {
        return red_token("empty-record", "record has zero tokens");
    }
    if (record.token_count() > options.max_record_tokens) {
        return red_token("record-oversize", "record exceeds max_record_tokens");
    }
    if (record.tags.size() > 32) {
        return red_token("record-schema", "too many tags");
    }
    for (const std::string & tag : record.tags) {
        if (!is_identifier(tag, 64, false)) {
            return red_token("record-schema", "invalid tag");
        }
    }
    if (!std::is_sorted(record.tags.begin(), record.tags.end()) ||
        std::adjacent_find(record.tags.begin(), record.tags.end()) != record.tags.end()) {
        return red_token("record-schema", "tags must be sorted and unique");
    }
    if (record.provenance_sha256 !=
        provenance_sha256(record.source_id, record.license_id, record.rights_basis)) {
        return red_token("provenance-tamper", "provenance digest mismatch");
    }
    if (record.content_sha256 != record_content_sha256(record)) {
        return red_token("record-tamper", "content digest mismatch");
    }
    std::string rule;
    const std::string * fields[] = {&record.record_id, &record.source_id, &record.group,
                                    &record.family, &record.license_id};
    for (const std::string * field : fields) {
        if (scan_secret(*field, rule)) {
            return red_token("secret-pattern", "metadata field matched " + rule);
        }
    }
    for (const std::string & tag : record.tags) {
        if (scan_secret(tag, rule)) {
            return red_token("secret-pattern", "tag matched " + rule);
        }
    }
    return ok_token("record");
}

// -----------------------------------------------------------------------------
// Bounded line reader
// -----------------------------------------------------------------------------

class LineReader {
public:
    LineReader(std::istream & in, std::size_t max_line_bytes, std::size_t max_file_bytes)
        : in_(in), max_line_bytes_(max_line_bytes), max_file_bytes_(max_file_bytes) {}

    bool next(std::string & line, uint64_t & offset, uint64_t & raw_bytes, bool & too_long) {
        line.clear();
        too_long = false;
        offset = read_total_ - pending_.size();
        for (;;) {
            const std::size_t newline = pending_.find('\n');
            if (newline != std::string::npos) {
                line.append(pending_, 0, newline);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                pending_.erase(0, newline + 1);
                raw_bytes = read_total_ - pending_.size() - offset;
                if (line.size() > max_line_bytes_) {
                    too_long = true;
                    return false;
                }
                return true;
            }
            line.append(pending_);
            pending_.clear();
            if (line.size() > max_line_bytes_) {
                too_long = true;
                return false;
            }
            char buffer[65536];
            in_.read(buffer, static_cast<std::streamsize>(sizeof buffer));
            const std::streamsize count = in_.gcount();
            if (count > 0) {
                read_total_ += static_cast<uint64_t>(count);
                pending_.assign(buffer, static_cast<std::size_t>(count));
                if (max_file_bytes_ != 0 && read_total_ > max_file_bytes_) {
                    file_too_large_ = true;
                }
                continue;
            }
            if (line.empty()) return false;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            raw_bytes = read_total_ - offset;
            if (line.size() > max_line_bytes_) {
                too_long = true;
                return false;
            }
            return true;
        }
    }

    bool file_too_large() const noexcept { return file_too_large_; }
    uint64_t consumed() const noexcept { return read_total_ - pending_.size(); }

private:
    std::istream & in_;
    std::size_t max_line_bytes_;
    std::size_t max_file_bytes_;
    std::string pending_;
    uint64_t read_total_ = 0;
    bool file_too_large_ = false;
};

std::string env_value(const char * name) {
    const char * value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

StatusToken fail_load(LoadReport & report, const StatusToken & token) {
    report.result = token;
    report.index.records.clear();
    report.receipt_json.clear();
    report.receipt_sha256.clear();
    return token;
}

StatusToken read_file_bounded(const std::string & path, std::size_t max_bytes,
                              std::string & out, const std::string & missing_reason) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return nodata_token(missing_reason, "cannot open file");
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) return nodata_token("file-unreadable", "cannot size file");
    if (static_cast<uint64_t>(size) > static_cast<uint64_t>(max_bytes)) {
        return red_token("file-too-large", "file exceeds configured byte limit");
    }
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<std::size_t>(size));
    if (!out.empty()) {
        in.read(&out[0], static_cast<std::streamsize>(out.size()));
        if (in.gcount() != static_cast<std::streamsize>(out.size())) {
            return nodata_token("file-unreadable", "short read");
        }
    }
    return ok_token("file");
}

// -----------------------------------------------------------------------------
// Streaming dataset validation
// -----------------------------------------------------------------------------

struct StreamState {
    StreamState(const LoadOptions & options_in, Manifest * manifest_in,
                LoadReport & report_in)
        : options(options_in), manifest(manifest_in), report(report_in) {}

    const LoadOptions & options;
    Manifest * manifest = nullptr; // null when no manifest is present
    LoadReport & report;
    std::set<std::string> skip_ids;
    std::set<std::string> seen_ids;
    std::set<std::string> seen_content;
    std::map<std::string, std::string> group_split;
    std::map<std::string, std::string> content_split;
    std::map<std::string, std::string> split_chain;
    std::map<std::string, uint64_t> split_count;
    std::map<std::string, uint64_t> source_count;
    std::string dataset_chain;
    std::string index_chain;
    uint64_t ordinal = 0;
};

std::string split_seed(const std::string & split) {
    return "cyber-llama.distill.split.v1:" + split;
}

const ProvenanceEntry * find_provenance(const Manifest & manifest,
                                        const std::string & source_id) {
    for (const ProvenanceEntry & entry : manifest.provenance) {
        if (entry.source_id == source_id) return &entry;
    }
    return nullptr;
}

bool manifest_has_split(const Manifest & manifest, const std::string & split) {
    for (const SplitEntry & entry : manifest.splits) {
        if (entry.split == split) return true;
    }
    return false;
}

std::string meta_key(const RecordMeta & meta) {
    std::string key;
    key += meta.record_id;
    key += '\n';
    key += meta.source_id;
    key += '\n';
    key += meta.group;
    key += '\n';
    key += meta.family;
    key += '\n';
    key += meta.split;
    key += '\n';
    key += std::to_string(meta.difficulty);
    key += '\n';
    key += std::to_string(meta.prompt_tokens);
    key += '\n';
    key += std::to_string(meta.response_tokens);
    key += '\n';
    key += meta.content_sha256;
    key += '\n';
    key += std::to_string(meta.ordinal);
    key += '\n';
    key += std::to_string(meta.byte_offset);
    key += '\n';
    key += std::to_string(meta.line_bytes);
    return key;
}

StatusToken process_line(StreamState & state, const std::string & line, uint64_t line_no,
                         uint64_t byte_offset, uint64_t raw_bytes) {
    const LoadOptions & options = state.options;
    if (line.empty()) {
        if (!options.allow_blank_lines) {
            return red_token("blank-line", "line " + std::to_string(line_no));
        }
        state.report.skipped.push_back("NODATA:blank-line");
        return ok_token("skipped");
    }

    JsonLimits limits;
    limits.max_bytes = line.size();
    JsonValue root;
    std::string err;
    if (!parse_json(line, limits, root, err)) {
        return red_token("malformed-json", "line " + std::to_string(line_no) + ": " + err);
    }

    Record record;
    StatusToken token = record_from_json(root, record);
    if (!token.ok()) return with_line(token, line_no);
    token = validate_record_fields(record, options);
    if (!token.ok()) return with_line(token, line_no);

    if (state.manifest != nullptr) {
        const ProvenanceEntry * provenance =
            find_provenance(*state.manifest, record.source_id);
        if (provenance == nullptr) {
            return red_token("provenance-missing", "line " + std::to_string(line_no));
        }
        Disposition disposition = Disposition::Unknown;
        if (!parse_disposition(provenance->disposition, disposition)) {
            return red_token("provenance-schema", "line " + std::to_string(line_no));
        }
        if (disposition != Disposition::Accepted) {
            return red_token("rights-denied", "line " + std::to_string(line_no));
        }
        RightsBasis ledger_basis = RightsBasis::Unknown;
        if (!parse_rights_basis(provenance->rights_basis, ledger_basis) ||
            !rights_exportable(ledger_basis)) {
            return red_token("rights-denied", "line " + std::to_string(line_no));
        }
        if (provenance->license_id != record.license_id ||
            provenance->rights_basis != record.rights_basis) {
            return red_token("provenance-mismatch", "line " + std::to_string(line_no));
        }
    }

    if (state.seen_ids.find(record.record_id) != state.seen_ids.end()) {
        return red_token("duplicate-id", "line " + std::to_string(line_no));
    }
    const auto group_it = state.group_split.find(record.group);
    if (group_it != state.group_split.end() && group_it->second != record.split &&
        options.require_split_isolation) {
        return red_token("split-leak-group", "line " + std::to_string(line_no));
    }
    const auto content_it = state.content_split.find(record.content_sha256);
    if (content_it != state.content_split.end() && content_it->second != record.split &&
        options.require_split_isolation) {
        return red_token("split-leak-content", "line " + std::to_string(line_no));
    }
    if (state.seen_content.find(record.content_sha256) != state.seen_content.end()) {
        return red_token("duplicate-content", "line " + std::to_string(line_no));
    }
    state.seen_ids.insert(record.record_id);
    state.seen_content.insert(record.content_sha256);
    state.group_split[record.group] = record.split;
    state.content_split[record.content_sha256] = record.split;

    if (state.skip_ids.find(record.record_id) != state.skip_ids.end()) {
        state.report.skipped.push_back("NODATA:record-skipped");
        return ok_token("skipped");
    }

    const std::string canonical = canonical_record_json(record);
    state.dataset_chain = chain_add(state.dataset_chain, canonical);
    auto split_it = state.split_chain.find(record.split);
    if (split_it == state.split_chain.end()) {
        split_it = state.split_chain
                       .emplace(record.split, chain_seed(split_seed(record.split)))
                       .first;
    }
    split_it->second = chain_add(split_it->second, canonical);
    ++state.split_count[record.split];
    ++state.source_count[record.source_id];

    RecordMeta meta;
    meta.record_id = record.record_id;
    meta.source_id = record.source_id;
    meta.group = record.group;
    meta.family = record.family;
    meta.split = record.split;
    meta.difficulty = record.difficulty;
    meta.prompt_tokens = record.prompt_tokens;
    meta.response_tokens = record.response_tokens;
    meta.content_sha256 = record.content_sha256;
    meta.ordinal = state.ordinal++;
    meta.byte_offset = byte_offset;
    meta.line_bytes = raw_bytes;
    state.index_chain = chain_add(state.index_chain, meta_key(meta));
    state.report.index.records.push_back(std::move(meta));
    return ok_token("record");
}

StatusToken finalize(StreamState & state) {
    const LoadOptions & options = state.options;
    LoadReport & report = state.report;
    report.record_count = state.ordinal;
    report.skipped_count = report.skipped.size();
    report.split_counts.clear();
    for (const auto & entry : state.split_count) {
        report.split_counts.push_back(SplitCount{entry.first, entry.second});
    }
    if (report.record_count == 0) {
        return nodata_token("empty-dataset", "no accepted records");
    }
    if (options.min_records != 0 && report.record_count < options.min_records) {
        return nodata_token("insufficient-records", "accepted records below min_records");
    }

    if (state.manifest != nullptr) {
        const Manifest & manifest = *state.manifest;
        if (manifest.record_count != report.record_count) {
            return red_token("manifest-count-mismatch", "record count differs from manifest");
        }
        for (const SplitEntry & entry : manifest.splits) {
            const auto count_it = state.split_count.find(entry.split);
            const uint64_t observed_count = count_it == state.split_count.end() ? 0 : count_it->second;
            if (observed_count != entry.record_count) {
                return red_token("split-count-mismatch", "split '" + entry.split + "'");
            }
            std::string observed_hash;
            if (observed_count == 0) {
                if (!options.allow_empty_splits) {
                    return red_token("split-empty", "split '" + entry.split + "'");
                }
                observed_hash = chain_seed(split_seed(entry.split));
            } else {
                const auto hash_it = state.split_chain.find(entry.split);
                observed_hash = hash_it == state.split_chain.end() ? std::string() : hash_it->second;
            }
            if (observed_hash != entry.records_sha256) {
                return red_token("split-tamper", "split '" + entry.split + "'");
            }
        }
        for (const auto & entry : state.split_count) {
            if (!manifest_has_split(manifest, entry.first)) {
                return red_token("split-unlisted", "split '" + entry.first + "'");
            }
        }
        if (manifest.dataset_sha256 != state.dataset_chain) {
            return red_token("dataset-tamper", "dataset digest mismatch");
        }
        for (const ProvenanceEntry & entry : manifest.provenance) {
            if (entry.disposition != disposition_name(Disposition::Accepted)) continue;
            const auto count_it = state.source_count.find(entry.source_id);
            if (count_it == state.source_count.end() || count_it->second == 0) {
                return red_token("provenance-unused", "accepted source has no records");
            }
        }
    }

    if (options.require_balanced_splits && report.split_counts.size() > 1) {
        const uint64_t first = report.split_counts.front().record_count;
        for (const SplitCount & entry : report.split_counts) {
            if (entry.record_count != first) {
                return red_token("splits-unbalanced", "split counts differ");
            }
        }
    }

    if (!options.expected_manifest_sha256.empty()) {
        if (state.manifest == nullptr ||
            options.expected_manifest_sha256 != state.manifest->manifest_sha256) {
            return red_token("tamper", "manifest digest does not match expected value");
        }
    }
    if (!options.expected_dataset_sha256.empty() &&
        options.expected_dataset_sha256 != state.dataset_chain) {
        return red_token("tamper", "dataset digest does not match expected value");
    }

    report.index.dataset_sha256 = state.dataset_chain;
    report.index.index_sha256 = state.index_chain;
    report.nodata.clear();
    if (state.manifest != nullptr) {
        report.manifest = *state.manifest;
        report.nodata = state.manifest->nodata;
    }
    report.nodata.insert(report.nodata.end(), report.skipped.begin(), report.skipped.end());
    std::sort(report.nodata.begin(), report.nodata.end());
    report.nodata.erase(std::unique(report.nodata.begin(), report.nodata.end()),
                        report.nodata.end());
    report.result = ok_token("validated");
    report.receipt_json = make_receipt_json(report);
    report.receipt_sha256 = sha256_hex(receipt_body_json(report));
    return report.result;
}

StatusToken stream_dataset(std::istream & in, const LoadOptions & options,
                           Manifest * manifest, LoadReport & report) {
    if (options.max_line_bytes == 0 || options.max_file_bytes == 0) {
        return fail_load(report, red_token("invalid-limit", "byte limits must be non-zero"));
    }
    const std::size_t max_file = std::min(options.max_file_bytes, kHardMaxFileBytes);
    StreamState state(options, manifest, report);
    for (const std::string & id : options.skip_record_ids) {
        state.skip_ids.insert(id);
    }
    state.dataset_chain = chain_seed("cyber-llama.distill.dataset.v1");
    state.index_chain = chain_seed("cyber-llama.distill.index.v1");

    LineReader reader(in, options.max_line_bytes, max_file);
    std::string line;
    uint64_t offset = 0;
    uint64_t raw_bytes = 0;
    bool too_long = false;
    uint64_t line_no = 0;
    while (reader.next(line, offset, raw_bytes, too_long)) {
        ++line_no;
        if (reader.file_too_large()) {
            return fail_load(report, red_token("file-too-large", "dataset exceeds byte limit"));
        }
        if (too_long) {
            return fail_load(report, red_token("line-too-large",
                                               "line " + std::to_string(line_no)));
        }
        StatusToken token = process_line(state, line, line_no, offset, raw_bytes);
        if (!token.ok()) return fail_load(report, token);
        if (report.index.records.size() > options.max_records) {
            return fail_load(report, red_token("record-limit-exceeded",
                                               "accepted records exceed max_records"));
        }
    }
    if (too_long) {
        return fail_load(report, red_token("line-too-large",
                                           "line " + std::to_string(line_no + 1)));
    }
    if (reader.file_too_large()) {
        return fail_load(report, red_token("file-too-large", "dataset exceeds byte limit"));
    }
    if (in.bad()) {
        return fail_load(report, nodata_token("read-error", "input stream failed"));
    }
    report.bytes_read = reader.consumed();
    StatusToken token = finalize(state);
    if (!token.ok()) return fail_load(report, token);
    return token;
}

// -----------------------------------------------------------------------------
// Curriculum ordering helpers
// -----------------------------------------------------------------------------

uint64_t key64_from_sha(const std::string & hex) {
    uint64_t value = 0;
    for (std::size_t i = 0; i < 16 && i < hex.size(); ++i) {
        const int digit = hex_value(hex[i]);
        if (digit < 0) break;
        value = (value << 4u) | static_cast<uint64_t>(digit);
    }
    return value;
}

struct KeyedRecord {
    uint64_t key = 0;
    uint64_t index = 0;
};

bool keyed_less(const KeyedRecord & a, const KeyedRecord & b) {
    if (a.key != b.key) return a.key < b.key;
    return a.index < b.index;
}

std::string batch_descriptor(const PackedBatch & batch) {
    std::string out = "cyber-llama.distill.batch.v1";
    out += "\nbatch_index=" + std::to_string(batch.batch_index);
    out += "\nepoch=" + std::to_string(batch.epoch);
    out += "\nshard_count=" + std::to_string(batch.shard_count);
    out += "\nshard_index=" + std::to_string(batch.shard_index);
    out += "\nseed=" + std::to_string(batch.seed);
    out += "\ncurriculum=" + batch.curriculum;
    out += "\ntoken_count=" + std::to_string(batch.token_count);
    out += "\nprompt_tokens=" + std::to_string(batch.prompt_tokens);
    out += "\nresponse_tokens=" + std::to_string(batch.response_tokens);
    out += "\npad_tokens=" + std::to_string(batch.pad_tokens);
    for (const PackedSample & sample : batch.samples) {
        out += "\nsample=" + sample.record_id + "," + std::to_string(sample.ordinal) + "," +
               std::to_string(sample.prompt_tokens) + "," +
               std::to_string(sample.response_tokens) + "," +
               std::to_string(sample.batch_offset);
    }
    for (const MaskRun & run : batch.mask_runs) {
        out += "\nmask=" + std::string(mask_kind_name(run.kind)) + "," +
               std::to_string(run.length);
    }
    return out;
}

} // namespace

// -----------------------------------------------------------------------------
// Public status and vocabulary helpers
// -----------------------------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "ok";
    case Status::NoData: return "nodata";
    case Status::Rejected: return "rejected";
    }
    return "unknown";
}

namespace {

std::string sanitize_reason(const std::string & reason) {
    std::string out;
    for (char c : reason) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-') {
            out.push_back(c);
        } else if (c == ' ' || c == '_' || c == ':') {
            out.push_back('-');
        }
    }
    if (out.empty()) out = "unspecified";
    return out;
}

} // namespace

StatusToken ok_token(std::string detail) {
    return StatusToken{Status::Ok, "OBSERVED", std::move(detail)};
}

StatusToken nodata_token(std::string reason, std::string detail) {
    return StatusToken{Status::NoData, "NODATA:" + sanitize_reason(reason), std::move(detail)};
}

StatusToken red_token(std::string reason, std::string detail) {
    return StatusToken{Status::Rejected, "RED:" + sanitize_reason(reason), std::move(detail)};
}

std::string sha256_hex(std::string_view bytes) {
    Sha256 hasher;
    hasher.update(bytes.data(), bytes.size());
    return hasher.finish_hex();
}

bool is_sha256_hex(std::string_view value) noexcept {
    if (value.size() != 64) return false;
    for (char c : value) {
        if (hex_value(c) < 0) return false;
    }
    return true;
}

const char * rights_basis_name(RightsBasis basis) noexcept {
    switch (basis) {
    case RightsBasis::Unknown: return "unknown";
    case RightsBasis::OwnerAuthorized: return "owner-authorized";
    case RightsBasis::Permissive: return "permissive";
    case RightsBasis::Proprietary: return "proprietary";
    case RightsBasis::NoLicense: return "no-license";
    case RightsBasis::PublicDomain: return "public-domain";
    case RightsBasis::OperatorOwned: return "operator-owned";
    }
    return "unknown";
}

bool parse_rights_basis(std::string_view name, RightsBasis & out) noexcept {
    for (int i = 0; i <= static_cast<int>(RightsBasis::OperatorOwned); ++i) {
        const RightsBasis basis = static_cast<RightsBasis>(i);
        if (name == rights_basis_name(basis)) {
            out = basis;
            return true;
        }
    }
    return false;
}

bool rights_exportable(RightsBasis basis) noexcept {
    switch (basis) {
    case RightsBasis::OwnerAuthorized:
    case RightsBasis::Permissive:
    case RightsBasis::PublicDomain:
    case RightsBasis::OperatorOwned:
        return true;
    case RightsBasis::Unknown:
    case RightsBasis::Proprietary:
    case RightsBasis::NoLicense:
        return false;
    }
    return false;
}

const char * disposition_name(Disposition disposition) noexcept {
    switch (disposition) {
    case Disposition::Accepted: return "accepted";
    case Disposition::Denied: return "denied";
    case Disposition::Quarantined: return "quarantined";
    case Disposition::NoLicense: return "no-license";
    case Disposition::Unknown: return "unknown";
    case Disposition::Duplicate: return "duplicate";
    }
    return "unknown";
}

bool parse_disposition(std::string_view name, Disposition & out) noexcept {
    for (int i = 0; i <= static_cast<int>(Disposition::Duplicate); ++i) {
        const Disposition disposition = static_cast<Disposition>(i);
        if (name == disposition_name(disposition)) {
            out = disposition;
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Record canonicalization
// -----------------------------------------------------------------------------

const char * record_schema() noexcept { return "cyber-llama.distill.record.v1"; }
const char * manifest_schema() noexcept { return "cyber-llama.distill.manifest.v1"; }
const char * checkpoint_schema() noexcept { return "cyber-llama.distill.checkpoint.v1"; }
const char * receipt_schema() noexcept { return "cyber-llama.distill.receipt.v1"; }

std::string canonical_record_body(const Record & record) {
    std::string out;
    out.reserve(512);
    out += "{\"schema\":";
    append_json_string(out, record.schema);
    out += ",\"record_id\":";
    append_json_string(out, record.record_id);
    out += ",\"source_id\":";
    append_json_string(out, record.source_id);
    out += ",\"group\":";
    append_json_string(out, record.group);
    out += ",\"family\":";
    append_json_string(out, record.family);
    out += ",\"split\":";
    append_json_string(out, record.split);
    out += ",\"difficulty\":";
    append_u64(out, record.difficulty);
    out += ",\"prompt_tokens\":";
    append_u64(out, record.prompt_tokens);
    out += ",\"response_tokens\":";
    append_u64(out, record.response_tokens);
    out += ",\"license_id\":";
    append_json_string(out, record.license_id);
    out += ",\"rights_basis\":";
    append_json_string(out, record.rights_basis);
    out += ",\"provenance_sha256\":";
    append_json_string(out, record.provenance_sha256);
    out += ",\"tags\":[";
    for (std::size_t i = 0; i < record.tags.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_json_string(out, record.tags[i]);
    }
    out += "]}";
    return out;
}

std::string canonical_record_json(const Record & record) {
    std::string body = canonical_record_body(record);
    body.pop_back(); // '}'
    body += ",\"content_sha256\":";
    append_json_string(body, record.content_sha256);
    body.push_back('}');
    return body;
}

std::string canonical_record_content(const Record & record) {
    std::string out;
    out.reserve(256);
    out += "{\"family\":";
    append_json_string(out, record.family);
    out += ",\"difficulty\":";
    append_u64(out, record.difficulty);
    out += ",\"prompt_tokens\":";
    append_u64(out, record.prompt_tokens);
    out += ",\"response_tokens\":";
    append_u64(out, record.response_tokens);
    out += ",\"tags\":[";
    for (std::size_t i = 0; i < record.tags.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_json_string(out, record.tags[i]);
    }
    out += "]}";
    return out;
}

std::string record_content_sha256(const Record & record) {
    return sha256_hex(canonical_record_content(record));
}

std::string provenance_sha256(const std::string & source_id,
                              const std::string & license_id,
                              const std::string & rights_basis) {
    std::string buffer = "cyber-llama.distill.provenance.v1";
    buffer += '\n';
    buffer += source_id;
    buffer += '\n';
    buffer += license_id;
    buffer += '\n';
    buffer += rights_basis;
    return sha256_hex(buffer);
}

void seal_record(Record & record) {
    record.provenance_sha256 =
        provenance_sha256(record.source_id, record.license_id, record.rights_basis);
    record.content_sha256 = record_content_sha256(record);
}

// -----------------------------------------------------------------------------
// Manifest
// -----------------------------------------------------------------------------

std::string manifest_body_json(const Manifest & manifest) {
    std::string out;
    out.reserve(1024);
    out += "{\"schema\":";
    append_json_string(out, manifest.schema);
    out += ",\"dataset_id\":";
    append_json_string(out, manifest.dataset_id);
    out += ",\"schema_version\":";
    append_json_string(out, manifest.schema_version);
    out += ",\"record_count\":";
    append_u64(out, manifest.record_count);
    out += ",\"splits\":[";
    for (std::size_t i = 0; i < manifest.splits.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += "{\"split\":";
        append_json_string(out, manifest.splits[i].split);
        out += ",\"record_count\":";
        append_u64(out, manifest.splits[i].record_count);
        out += ",\"records_sha256\":";
        append_json_string(out, manifest.splits[i].records_sha256);
        out.push_back('}');
    }
    out += "],\"provenance\":[";
    for (std::size_t i = 0; i < manifest.provenance.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += "{\"source_id\":";
        append_json_string(out, manifest.provenance[i].source_id);
        out += ",\"license_id\":";
        append_json_string(out, manifest.provenance[i].license_id);
        out += ",\"rights_basis\":";
        append_json_string(out, manifest.provenance[i].rights_basis);
        out += ",\"disposition\":";
        append_json_string(out, manifest.provenance[i].disposition);
        out += ",\"reason\":";
        append_json_string(out, manifest.provenance[i].reason);
        out.push_back('}');
    }
    out += "],\"nodata\":[";
    for (std::size_t i = 0; i < manifest.nodata.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_json_string(out, manifest.nodata[i]);
    }
    out += "],\"dataset_sha256\":";
    append_json_string(out, manifest.dataset_sha256);
    out.push_back('}');
    return out;
}

std::string manifest_to_json(const Manifest & manifest) {
    std::string body = manifest_body_json(manifest);
    body.pop_back();
    body += ",\"manifest_sha256\":";
    append_json_string(body, manifest.manifest_sha256);
    body.push_back('}');
    return body;
}

void seal_manifest(Manifest & manifest) {
    std::sort(manifest.splits.begin(), manifest.splits.end(),
              [](const SplitEntry & a, const SplitEntry & b) { return a.split < b.split; });
    std::sort(manifest.provenance.begin(), manifest.provenance.end(),
              [](const ProvenanceEntry & a, const ProvenanceEntry & b) {
                  return a.source_id < b.source_id;
              });
    std::sort(manifest.nodata.begin(), manifest.nodata.end());
    manifest.nodata.erase(std::unique(manifest.nodata.begin(), manifest.nodata.end()),
                          manifest.nodata.end());
    manifest.manifest_sha256 = sha256_hex(manifest_body_json(manifest));
}

StatusToken parse_manifest_json(std::string_view bytes, Manifest & out,
                                const JsonLimits & limits) {
    out = Manifest{};
    JsonValue root;
    std::string err;
    if (!parse_json(bytes, limits, root, err)) {
        return red_token("manifest-malformed", err);
    }
    if (root.type != JsonValue::Type::Object) {
        return red_token("manifest-schema", "manifest is not a JSON object");
    }
    if (!exact_fields(root,
                      {"schema", "dataset_id", "schema_version", "record_count", "splits",
                       "provenance", "nodata", "dataset_sha256", "manifest_sha256"},
                      err)) {
        return red_token("manifest-schema", err);
    }
    Manifest manifest;
    if (!read_string(root, "schema", manifest.schema, err) ||
        !read_string(root, "dataset_id", manifest.dataset_id, err) ||
        !read_string(root, "schema_version", manifest.schema_version, err) ||
        !read_string(root, "dataset_sha256", manifest.dataset_sha256, err) ||
        !read_string(root, "manifest_sha256", manifest.manifest_sha256, err)) {
        return red_token("manifest-schema", err);
    }
    if (!read_uint(root, "record_count", manifest.record_count, err)) {
        return red_token("manifest-schema", err);
    }
    if (manifest.schema != manifest_schema()) {
        return red_token("manifest-schema", "unexpected manifest schema");
    }
    if (manifest.schema_version != "1") {
        return red_token("manifest-schema", "unsupported schema_version");
    }
    if (!is_identifier(manifest.dataset_id, 128, true)) {
        return red_token("manifest-schema", "invalid dataset_id");
    }
    if (!is_sha256_hex(manifest.dataset_sha256) ||
        !is_sha256_hex(manifest.manifest_sha256)) {
        return red_token("manifest-schema", "invalid digest");
    }

    const JsonValue * splits = root.find("splits");
    if (splits == nullptr || splits->type != JsonValue::Type::Array) {
        return red_token("manifest-schema", "field 'splits' must be an array");
    }
    std::string previous;
    for (const JsonValue & item : splits->array) {
        if (item.type != JsonValue::Type::Object) {
            return red_token("manifest-schema", "split entry is not an object");
        }
        if (!exact_fields(item, {"split", "record_count", "records_sha256"}, err)) {
            return red_token("manifest-schema", err);
        }
        SplitEntry entry;
        if (!read_string(item, "split", entry.split, err) ||
            !read_uint(item, "record_count", entry.record_count, err) ||
            !read_string(item, "records_sha256", entry.records_sha256, err)) {
            return red_token("manifest-schema", err);
        }
        if (!is_split_name(entry.split)) {
            return red_token("manifest-schema", "invalid split name");
        }
        if (!is_sha256_hex(entry.records_sha256)) {
            return red_token("manifest-schema", "invalid split digest");
        }
        if (!previous.empty() && entry.split <= previous) {
            return red_token("manifest-schema", "splits must be sorted and unique");
        }
        previous = entry.split;
        manifest.splits.push_back(std::move(entry));
    }

    const JsonValue * provenance = root.find("provenance");
    if (provenance == nullptr || provenance->type != JsonValue::Type::Array) {
        return red_token("manifest-schema", "field 'provenance' must be an array");
    }
    previous.clear();
    for (const JsonValue & item : provenance->array) {
        if (item.type != JsonValue::Type::Object) {
            return red_token("manifest-schema", "provenance entry is not an object");
        }
        if (!exact_fields(item, {"source_id", "license_id", "rights_basis", "disposition",
                                 "reason"},
                          err)) {
            return red_token("manifest-schema", err);
        }
        ProvenanceEntry entry;
        if (!read_string(item, "source_id", entry.source_id, err) ||
            !read_string(item, "license_id", entry.license_id, err) ||
            !read_string(item, "rights_basis", entry.rights_basis, err) ||
            !read_string(item, "disposition", entry.disposition, err) ||
            !read_string(item, "reason", entry.reason, err)) {
            return red_token("manifest-schema", err);
        }
        if (!is_identifier(entry.source_id, 256, true)) {
            return red_token("manifest-schema", "invalid provenance source_id");
        }
        if (!is_license_id(entry.license_id)) {
            return red_token("manifest-schema", "invalid provenance license_id");
        }
        RightsBasis basis = RightsBasis::Unknown;
        if (!parse_rights_basis(entry.rights_basis, basis)) {
            return red_token("manifest-schema", "unknown provenance rights_basis");
        }
        Disposition disposition = Disposition::Unknown;
        if (!parse_disposition(entry.disposition, disposition)) {
            return red_token("manifest-schema", "unknown provenance disposition");
        }
        if (disposition == Disposition::Accepted && !rights_exportable(basis)) {
            return red_token("rights-denied", "accepted provenance is not exportable");
        }
        if (!is_provenance_reason(entry.reason)) {
            return red_token("manifest-schema", "invalid provenance reason");
        }
        if (!previous.empty() && entry.source_id <= previous) {
            return red_token("manifest-schema", "provenance must be sorted and unique");
        }
        previous = entry.source_id;
        std::string rule;
        if (scan_secret(entry.source_id, rule) || scan_secret(entry.license_id, rule) ||
            scan_secret(entry.reason, rule)) {
            return red_token("secret-pattern", "manifest metadata matched " + rule);
        }
        manifest.provenance.push_back(std::move(entry));
    }

    const JsonValue * nodata = root.find("nodata");
    if (nodata == nullptr || nodata->type != JsonValue::Type::Array) {
        return red_token("manifest-schema", "field 'nodata' must be an array");
    }
    previous.clear();
    for (const JsonValue & item : nodata->array) {
        if (item.type != JsonValue::Type::String) {
            return red_token("manifest-schema", "nodata entries must be strings");
        }
        const std::string & value = item.string;
        if (value.compare(0, 7, "NODATA:") != 0 ||
            !is_reason_token(std::string_view(value).substr(7))) {
            return red_token("manifest-schema", "invalid nodata token");
        }
        if (!previous.empty() && value <= previous) {
            return red_token("manifest-schema", "nodata must be sorted and unique");
        }
        previous = value;
        manifest.nodata.push_back(value);
    }

    uint64_t sum = 0;
    for (const SplitEntry & entry : manifest.splits) {
        if (sum > std::numeric_limits<uint64_t>::max() - entry.record_count) {
            return red_token("manifest-schema", "split count overflow");
        }
        sum += entry.record_count;
    }
    if (sum != manifest.record_count) {
        return red_token("manifest-count-mismatch", "record_count differs from split sum");
    }
    if (manifest.manifest_sha256 != sha256_hex(manifest_body_json(manifest))) {
        return red_token("manifest-tamper", "manifest digest mismatch");
    }
    out = std::move(manifest);
    return ok_token("manifest");
}

StatusToken build_manifest(const std::string & dataset_id,
                           const std::vector<Record> & records,
                           Manifest & out) {
    out = Manifest{};
    if (!is_identifier(dataset_id, 128, true)) {
        return red_token("manifest-schema", "invalid dataset_id");
    }
    if (records.empty()) {
        return nodata_token("empty-dataset", "cannot build a manifest for no records");
    }
    Manifest manifest;
    manifest.schema = manifest_schema();
    manifest.dataset_id = dataset_id;
    manifest.schema_version = "1";
    manifest.record_count = records.size();

    std::map<std::string, std::string> split_chain;
    std::map<std::string, uint64_t> split_count;
    std::map<std::string, ProvenanceEntry> provenance;
    std::set<std::string> seen_ids;
    std::set<std::string> seen_content;
    std::map<std::string, std::string> group_split;
    std::string dataset_chain = chain_seed("cyber-llama.distill.dataset.v1");
    const LoadOptions defaults;

    for (const Record & record : records) {
        StatusToken token = validate_record_fields(record, defaults);
        if (!token.ok()) return token;
        if (seen_ids.find(record.record_id) != seen_ids.end()) {
            return red_token("duplicate-id", "duplicate record_id");
        }
        const auto group_it = group_split.find(record.group);
        if (group_it != group_split.end() && group_it->second != record.split) {
            return red_token("split-leak-group", "group crosses splits");
        }
        if (seen_content.find(record.content_sha256) != seen_content.end()) {
            return red_token("duplicate-content", "duplicate content digest");
        }
        seen_ids.insert(record.record_id);
        seen_content.insert(record.content_sha256);
        group_split[record.group] = record.split;

        const std::string canonical = canonical_record_json(record);
        dataset_chain = chain_add(dataset_chain, canonical);
        auto split_it = split_chain.find(record.split);
        if (split_it == split_chain.end()) {
            split_it = split_chain.emplace(record.split,
                                           chain_seed(split_seed(record.split))).first;
        }
        split_it->second = chain_add(split_it->second, canonical);
        ++split_count[record.split];
        ProvenanceEntry entry;
        entry.source_id = record.source_id;
        entry.license_id = record.license_id;
        entry.rights_basis = record.rights_basis;
        entry.disposition = disposition_name(Disposition::Accepted);
        entry.reason = "OK:accepted";
        const auto existing = provenance.find(entry.source_id);
        if (existing != provenance.end() &&
            (existing->second.license_id != entry.license_id ||
             existing->second.rights_basis != entry.rights_basis)) {
            return red_token("provenance-conflict",
                             "one source declared with conflicting rights metadata");
        }
        provenance[entry.source_id] = std::move(entry);
    }

    for (const auto & entry : split_count) {
        manifest.splits.push_back(
            SplitEntry{entry.first, entry.second, split_chain[entry.first]});
    }
    for (const auto & entry : provenance) {
        manifest.provenance.push_back(entry.second);
    }
    manifest.dataset_sha256 = dataset_chain;
    seal_manifest(manifest);
    out = std::move(manifest);
    return ok_token("manifest");
}

// -----------------------------------------------------------------------------
// File loader and in-memory validator
// -----------------------------------------------------------------------------

StatusToken load_dataset(const LoadOptions & options, LoadReport & out) {
    out = LoadReport{};
    LoadOptions effective = options;
    effective.path = options.path.empty() ? env_value("CYBER_LLAMA_DISTILL_DATA_PATH")
                                          : options.path;
    effective.manifest_path = options.manifest_path.empty()
                                  ? env_value("CYBER_LLAMA_DISTILL_MANIFEST_PATH")
                                  : options.manifest_path;
    effective.expected_manifest_sha256 =
        options.expected_manifest_sha256.empty()
            ? env_value("CYBER_LLAMA_DISTILL_MANIFEST_SHA256")
            : options.expected_manifest_sha256;
    effective.expected_dataset_sha256 =
        options.expected_dataset_sha256.empty()
            ? env_value("CYBER_LLAMA_DISTILL_DATASET_SHA256")
            : options.expected_dataset_sha256;

    if (effective.path.empty()) {
        return fail_load(out, nodata_token("path-unset", "no dataset path"));
    }
    out.resolved_path = effective.path;
    if (!effective.expected_manifest_sha256.empty() &&
        !is_sha256_hex(effective.expected_manifest_sha256)) {
        return fail_load(out, red_token("expected-sha-invalid", "manifest digest"));
    }
    if (!effective.expected_dataset_sha256.empty() &&
        !is_sha256_hex(effective.expected_dataset_sha256)) {
        return fail_load(out, red_token("expected-sha-invalid", "dataset digest"));
    }
    if (effective.manifest_path.empty() && !effective.expected_manifest_sha256.empty()) {
        return fail_load(out, nodata_token("manifest-path-unset", "expected digest without manifest"));
    }

    Manifest manifest;
    Manifest * manifest_ptr = nullptr;
    if (!effective.manifest_path.empty()) {
        out.resolved_manifest_path = effective.manifest_path;
        std::string bytes;
        StatusToken token = read_file_bounded(effective.manifest_path, kDefaultMaxJsonBytes,
                                              bytes, "manifest-file-missing");
        if (!token.ok()) return fail_load(out, token);
        token = parse_manifest_json(bytes, manifest);
        if (!token.ok()) return fail_load(out, token);
        if (!effective.expected_manifest_sha256.empty() &&
            manifest.manifest_sha256 != effective.expected_manifest_sha256) {
            return fail_load(out, red_token("tamper", "manifest digest mismatch"));
        }
        manifest_ptr = &manifest;
        out.manifest_present = true;
    } else if (effective.require_manifest) {
        return fail_load(out, nodata_token("manifest-path-unset", "manifest is required"));
    }

    std::ifstream in(effective.path, std::ios::binary);
    if (!in) {
        return fail_load(out, nodata_token("file-missing", "cannot open dataset file"));
    }
    StatusToken token = stream_dataset(in, effective, manifest_ptr, out);
    if (!token.ok()) return token;
    out.manifest_present = manifest_ptr != nullptr;
    return token;
}

StatusToken validate_jsonl(std::string_view jsonl, const Manifest * manifest,
                           const LoadOptions & options, LoadReport & out) {
    out = LoadReport{};
    if (jsonl.size() > options.max_file_bytes) {
        return fail_load(out, red_token("file-too-large", "input exceeds byte limit"));
    }
    Manifest local;
    Manifest * manifest_ptr = nullptr;
    if (manifest != nullptr) {
        local = *manifest;
        manifest_ptr = &local;
        out.manifest_present = true;
        out.manifest = local;
    }
    out.resolved_path = "memory";
    std::istringstream in((std::string(jsonl)));
    return stream_dataset(in, options, manifest_ptr, out);
}

StatusToken read_record(const std::string & path, const RecordMeta & meta, Record & out,
                        const LoadOptions & options) {
    out = Record{};
    if (path.empty()) return nodata_token("path-unset", "no dataset path");
    std::ifstream in(path, std::ios::binary);
    if (!in) return nodata_token("file-missing", "cannot open dataset file");
    if (meta.byte_offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        return red_token("record-tamper", "record offset out of range");
    }
    in.seekg(static_cast<std::streamoff>(meta.byte_offset), std::ios::beg);
    if (!in) return nodata_token("file-unreadable", "cannot seek to record offset");
    LineReader reader(in, options.max_line_bytes, 0);
    std::string line;
    uint64_t offset = 0;
    uint64_t raw_bytes = 0;
    bool too_long = false;
    if (!reader.next(line, offset, raw_bytes, too_long)) {
        if (too_long) return red_token("line-too-large", "record line exceeds byte limit");
        return nodata_token("record-missing", "record line not found");
    }
    if (raw_bytes != meta.line_bytes) {
        return red_token("record-tamper", "record line length mismatch");
    }
    JsonLimits limits;
    limits.max_bytes = line.size();
    JsonValue root;
    std::string err;
    if (!parse_json(line, limits, root, err)) {
        return red_token("malformed-json", err);
    }
    Record record;
    StatusToken token = record_from_json(root, record);
    if (!token.ok()) return token;
    token = validate_record_fields(record, options);
    if (!token.ok()) return token;
    if (record.record_id != meta.record_id ||
        record.content_sha256 != meta.content_sha256 ||
        record.split != meta.split) {
        return red_token("record-tamper", "record metadata does not match index");
    }
    out = std::move(record);
    return ok_token("record");
}

// -----------------------------------------------------------------------------
// Receipts
// -----------------------------------------------------------------------------

std::string receipt_body_json(const LoadReport & report) {
    std::string out;
    out += "{\"schema\":";
    append_json_string(out, receipt_schema());
    out += ",\"status\":";
    append_json_string(out, report.result.token);
    out += ",\"dataset_id\":";
    append_json_string(out, report.manifest_present ? report.manifest.dataset_id : std::string());
    out += ",\"manifest_sha256\":";
    append_json_string(out, report.manifest_present ? report.manifest.manifest_sha256
                                                   : std::string());
    out += ",\"dataset_sha256\":";
    append_json_string(out, report.index.dataset_sha256);
    out += ",\"index_sha256\":";
    append_json_string(out, report.index.index_sha256);
    out += ",\"record_count\":";
    append_u64(out, report.record_count);
    out += ",\"skipped_count\":";
    append_u64(out, report.skipped_count);
    out += ",\"splits\":[";
    for (std::size_t i = 0; i < report.split_counts.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += "{\"split\":";
        append_json_string(out, report.split_counts[i].split);
        out += ",\"record_count\":";
        append_u64(out, report.split_counts[i].record_count);
        out.push_back('}');
    }
    out += "],\"nodata\":[";
    for (std::size_t i = 0; i < report.nodata.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_json_string(out, report.nodata[i]);
    }
    out += "]}";
    return out;
}

std::string make_receipt_json(const LoadReport & report) {
    const std::string body = receipt_body_json(report);
    std::string out = body;
    out.pop_back();
    out += ",\"receipt_sha256\":";
    append_json_string(out, sha256_hex(body));
    out.push_back('}');
    return out;
}

// -----------------------------------------------------------------------------
// Checkpoint
// -----------------------------------------------------------------------------

std::string checkpoint_body_json(const Checkpoint & checkpoint) {
    std::string out;
    out += "{\"schema\":";
    append_json_string(out, checkpoint.schema);
    out += ",\"epoch\":";
    append_u64(out, checkpoint.epoch);
    out += ",\"shard_count\":";
    append_u64(out, checkpoint.shard_count);
    out += ",\"shard_index\":";
    append_u64(out, checkpoint.shard_index);
    out += ",\"seed\":";
    append_json_string(out, std::to_string(checkpoint.seed));
    out += ",\"curriculum\":";
    append_json_string(out, checkpoint.curriculum);
    out += ",\"max_batch_tokens\":";
    append_u64(out, checkpoint.max_batch_tokens);
    out += ",\"max_records_per_batch\":";
    append_u64(out, checkpoint.max_records_per_batch);
    out += ",\"pad_to_budget\":";
    append_bool(out, checkpoint.pad_to_budget);
    out += ",\"batch_cursor\":";
    append_u64(out, checkpoint.batch_cursor);
    out += ",\"record_cursor\":";
    append_u64(out, checkpoint.record_cursor);
    out += ",\"cursor_sha256\":";
    append_json_string(out, checkpoint.cursor_sha256);
    out += ",\"order_sha256\":";
    append_json_string(out, checkpoint.order_sha256);
    out += ",\"index_sha256\":";
    append_json_string(out, checkpoint.index_sha256);
    out += ",\"dataset_sha256\":";
    append_json_string(out, checkpoint.dataset_sha256);
    out.push_back('}');
    return out;
}

std::string checkpoint_to_json(const Checkpoint & checkpoint) {
    std::string body = checkpoint_body_json(checkpoint);
    body.pop_back();
    body += ",\"checkpoint_sha256\":";
    append_json_string(body, checkpoint.checkpoint_sha256);
    body.push_back('}');
    return body;
}

StatusToken parse_checkpoint_json(std::string_view bytes, Checkpoint & out,
                                  const JsonLimits & limits) {
    out = Checkpoint{};
    JsonValue root;
    std::string err;
    if (!parse_json(bytes, limits, root, err)) {
        return red_token("checkpoint-malformed", err);
    }
    if (root.type != JsonValue::Type::Object) {
        return red_token("checkpoint-schema", "checkpoint is not an object");
    }
    if (!exact_fields(root,
                      {"schema", "epoch", "shard_count", "shard_index", "seed",
                       "curriculum", "max_batch_tokens", "max_records_per_batch",
                       "pad_to_budget", "batch_cursor", "record_cursor", "cursor_sha256",
                       "order_sha256", "index_sha256", "dataset_sha256",
                       "checkpoint_sha256"},
                      err)) {
        return red_token("checkpoint-schema", err);
    }
    Checkpoint checkpoint;
    if (!read_string(root, "schema", checkpoint.schema, err) ||
        !read_string(root, "curriculum", checkpoint.curriculum, err) ||
        !read_string(root, "cursor_sha256", checkpoint.cursor_sha256, err) ||
        !read_string(root, "order_sha256", checkpoint.order_sha256, err) ||
        !read_string(root, "index_sha256", checkpoint.index_sha256, err) ||
        !read_string(root, "dataset_sha256", checkpoint.dataset_sha256, err) ||
        !read_string(root, "checkpoint_sha256", checkpoint.checkpoint_sha256, err)) {
        return red_token("checkpoint-schema", err);
    }
    uint64_t epoch = 0, shard_count = 0, shard_index = 0, max_batch_tokens = 0;
    uint64_t max_records = 0, batch_cursor = 0, record_cursor = 0;
    if (!read_uint(root, "epoch", epoch, err) ||
        !read_uint(root, "shard_count", shard_count, err) ||
        !read_uint(root, "shard_index", shard_index, err) ||
        !read_uint(root, "max_batch_tokens", max_batch_tokens, err) ||
        !read_uint(root, "max_records_per_batch", max_records, err) ||
        !read_uint(root, "batch_cursor", batch_cursor, err) ||
        !read_uint(root, "record_cursor", record_cursor, err) ||
        !read_bool(root, "pad_to_budget", checkpoint.pad_to_budget, err)) {
        return red_token("checkpoint-schema", err);
    }
    const JsonValue * seed_field = root.find("seed");
    if (seed_field == nullptr || seed_field->type != JsonValue::Type::String ||
        seed_field->string.empty()) {
        return red_token("checkpoint-schema", "field 'seed' must be a decimal string");
    }
    for (char c : seed_field->string) {
        if (c < '0' || c > '9') {
            return red_token("checkpoint-schema", "field 'seed' must be a decimal string");
        }
    }
    errno = 0;
    char * end = nullptr;
    const unsigned long long seed = std::strtoull(seed_field->string.c_str(), &end, 10);
    if (errno == ERANGE || end == nullptr || *end != '\0') {
        return red_token("checkpoint-schema", "seed out of range");
    }
    const uint64_t u32_max = std::numeric_limits<uint32_t>::max();
    if (epoch > u32_max || shard_count > u32_max || shard_index > u32_max ||
        max_records > u32_max) {
        return red_token("checkpoint-schema", "checkpoint integer out of range");
    }
    checkpoint.seed = static_cast<uint64_t>(seed);
    checkpoint.epoch = static_cast<uint32_t>(epoch);
    checkpoint.shard_count = static_cast<uint32_t>(shard_count);
    checkpoint.shard_index = static_cast<uint32_t>(shard_index);
    checkpoint.max_batch_tokens = max_batch_tokens;
    checkpoint.max_records_per_batch = static_cast<uint32_t>(max_records);
    checkpoint.batch_cursor = batch_cursor;
    checkpoint.record_cursor = record_cursor;

    if (checkpoint.schema != checkpoint_schema()) {
        return red_token("checkpoint-schema", "unexpected checkpoint schema");
    }
    if (checkpoint.shard_count == 0 || checkpoint.shard_index >= checkpoint.shard_count) {
        return red_token("checkpoint-schema", "invalid shard selection");
    }
    if (checkpoint.max_batch_tokens == 0) {
        return red_token("checkpoint-schema", "max_batch_tokens must be non-zero");
    }
    CurriculumMode mode = CurriculumMode::Mixed;
    if (!parse_curriculum_mode(checkpoint.curriculum, mode)) {
        return red_token("checkpoint-schema", "unknown curriculum mode");
    }
    (void) mode;
    if (!is_sha256_hex(checkpoint.cursor_sha256) ||
        !is_sha256_hex(checkpoint.order_sha256) ||
        !is_sha256_hex(checkpoint.index_sha256) ||
        !is_sha256_hex(checkpoint.dataset_sha256)) {
        return red_token("checkpoint-schema", "invalid checkpoint digest");
    }
    if (checkpoint.checkpoint_sha256 != sha256_hex(checkpoint_body_json(checkpoint))) {
        return red_token("checkpoint-tamper", "checkpoint digest mismatch");
    }
    out = std::move(checkpoint);
    return ok_token("checkpoint");
}

// -----------------------------------------------------------------------------
// Batch iterator
// -----------------------------------------------------------------------------

const char * curriculum_mode_name(CurriculumMode mode) noexcept {
    switch (mode) {
    case CurriculumMode::Sequential: return "sequential";
    case CurriculumMode::Shuffled: return "shuffled";
    case CurriculumMode::LengthBucketed: return "length-bucketed";
    case CurriculumMode::DifficultyRamped: return "difficulty-ramped";
    case CurriculumMode::FamilyRoundRobin: return "family-round-robin";
    case CurriculumMode::Mixed: return "mixed";
    }
    return "mixed";
}

bool parse_curriculum_mode(std::string_view name, CurriculumMode & out) noexcept {
    for (int i = 0; i <= static_cast<int>(CurriculumMode::Mixed); ++i) {
        const CurriculumMode mode = static_cast<CurriculumMode>(i);
        if (name == curriculum_mode_name(mode)) {
            out = mode;
            return true;
        }
    }
    return false;
}

const char * mask_kind_name(MaskKind kind) noexcept {
    switch (kind) {
    case MaskKind::Pad: return "pad";
    case MaskKind::Prompt: return "prompt";
    case MaskKind::Response: return "response";
    }
    return "pad";
}

BatchIterator::BatchIterator(const DatasetIndex & index, const IteratorConfig & config)
    : index_(&index), config_(config) {
    build_order();
    cursor_sha256_ = initial_cursor();
}

std::string BatchIterator::tie_key(uint64_t record_index) const {
    const RecordMeta & meta = index_->records[record_index];
    return sha256_hex(std::to_string(config_.seed) + "\n" + meta.record_id);
}

std::string BatchIterator::initial_cursor() const {
    std::string material = "cyber-llama.distill.cursor.v1";
    material += "\nseed=" + std::to_string(config_.seed);
    material += "\nshard_count=" + std::to_string(config_.shard_count);
    material += "\nshard_index=" + std::to_string(config_.shard_index);
    material += "\ncurriculum=" + std::string(curriculum_mode_name(config_.mode));
    material += "\nmax_batch_tokens=" + std::to_string(config_.max_batch_tokens);
    material += "\nmax_records_per_batch=" + std::to_string(config_.max_records_per_batch);
    material += "\npad_to_budget=" + std::string(config_.pad_to_budget ? "1" : "0");
    material += "\nepoch=" + std::to_string(config_.epoch);
    return sha256_hex(material);
}

void BatchIterator::build_order() {
    const std::size_t count = index_->records.size();
    std::vector<KeyedRecord> keyed;
    keyed.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const uint64_t index = static_cast<uint64_t>(i);
        const uint64_t key =
            config_.shuffle ? key64_from_sha(tie_key(index)) : index;
        keyed.push_back(KeyedRecord{key, index});
    }
    std::vector<uint64_t> ordered;
    ordered.reserve(count);
    switch (config_.mode) {
    case CurriculumMode::Sequential:
        for (std::size_t i = 0; i < count; ++i) ordered.push_back(static_cast<uint64_t>(i));
        break;
    case CurriculumMode::Shuffled:
        std::sort(keyed.begin(), keyed.end(), keyed_less);
        for (const KeyedRecord & item : keyed) ordered.push_back(item.index);
        break;
    case CurriculumMode::LengthBucketed: {
        std::sort(keyed.begin(), keyed.end(), [this](const KeyedRecord & a, const KeyedRecord & b) {
            const uint64_t bucket_a = index_->records[a.index].token_count() / 128u;
            const uint64_t bucket_b = index_->records[b.index].token_count() / 128u;
            if (bucket_a != bucket_b) return bucket_a < bucket_b;
            return keyed_less(a, b);
        });
        for (const KeyedRecord & item : keyed) ordered.push_back(item.index);
        break;
    }
    case CurriculumMode::DifficultyRamped: {
        std::sort(keyed.begin(), keyed.end(), [this](const KeyedRecord & a, const KeyedRecord & b) {
            const uint32_t difficulty_a = index_->records[a.index].difficulty;
            const uint32_t difficulty_b = index_->records[b.index].difficulty;
            if (difficulty_a != difficulty_b) return difficulty_a < difficulty_b;
            return keyed_less(a, b);
        });
        for (const KeyedRecord & item : keyed) ordered.push_back(item.index);
        break;
    }
    case CurriculumMode::FamilyRoundRobin: {
        std::map<std::string, std::vector<KeyedRecord>> families;
        for (const KeyedRecord & item : keyed) {
            families[index_->records[item.index].family].push_back(item);
        }
        for (auto & entry : families) {
            std::sort(entry.second.begin(), entry.second.end(), keyed_less);
        }
        std::size_t round = 0;
        bool more = true;
        while (more) {
            more = false;
            for (auto & entry : families) {
                if (round < entry.second.size()) {
                    ordered.push_back(entry.second[round].index);
                    more = true;
                }
            }
            ++round;
        }
        break;
    }
    case CurriculumMode::Mixed: {
        std::map<std::pair<uint32_t, std::string>, std::vector<KeyedRecord>> stages;
        for (const KeyedRecord & item : keyed) {
            const RecordMeta & meta = index_->records[item.index];
            const uint32_t stage = std::min<uint32_t>(4u, meta.difficulty * 5u / 101u);
            stages[std::make_pair(stage, meta.family)].push_back(item);
        }
        for (auto & entry : stages) {
            std::sort(entry.second.begin(), entry.second.end(),
                      [this](const KeyedRecord & a, const KeyedRecord & b) {
                          const uint64_t tokens_a = index_->records[a.index].token_count();
                          const uint64_t tokens_b = index_->records[b.index].token_count();
                          if (tokens_a != tokens_b) return tokens_a < tokens_b;
                          return keyed_less(a, b);
                      });
        }
        for (uint32_t stage = 0; stage <= 4; ++stage) {
            std::size_t round = 0;
            bool more = true;
            while (more) {
                more = false;
                for (auto & entry : stages) {
                    if (entry.first.first != stage) continue;
                    if (round < entry.second.size()) {
                        ordered.push_back(entry.second[round].index);
                        more = true;
                    }
                }
                ++round;
            }
        }
        break;
    }
    }

    order_.clear();
    order_.reserve(ordered.size());
    for (std::size_t position = 0; position < ordered.size(); ++position) {
        if (config_.shard_count == 1 ||
            position % static_cast<std::size_t>(config_.shard_count) ==
                static_cast<std::size_t>(config_.shard_index)) {
            order_.push_back(ordered[position]);
        }
    }

    std::string material = "cyber-llama.distill.order.v1";
    material += "\nseed=" + std::to_string(config_.seed);
    material += "\nshard_count=" + std::to_string(config_.shard_count);
    material += "\nshard_index=" + std::to_string(config_.shard_index);
    material += "\ncurriculum=" + std::string(curriculum_mode_name(config_.mode));
    std::string chain = sha256_hex(material);
    for (uint64_t index : order_) {
        chain = chain_add(chain, index_->records[index].record_id);
    }
    order_sha256_ = chain;
}

StatusToken BatchIterator::next(PackedBatch & out) {
    out = PackedBatch{};
    if (config_.shard_count == 0 || config_.shard_index >= config_.shard_count) {
        return red_token("invalid-shard", "shard selection out of range");
    }
    if (config_.max_batch_tokens == 0) {
        return red_token("invalid-limit", "max_batch_tokens must be non-zero");
    }
    if (finished_ || position_ >= order_.size()) {
        finished_ = true;
        return nodata_token("end-of-stream", "no more batches");
    }

    out.batch_index = batch_cursor_;
    out.epoch = config_.epoch;
    out.shard_count = config_.shard_count;
    out.shard_index = config_.shard_index;
    out.seed = config_.seed;
    out.curriculum = curriculum_mode_name(config_.mode);

    uint64_t used = 0;
    while (position_ < order_.size()) {
        const RecordMeta & meta = index_->records[order_[position_]];
        const uint64_t tokens = meta.token_count();
        if (tokens == 0) {
            return red_token("empty-record", "record has zero tokens");
        }
        if (tokens > config_.max_batch_tokens) {
            return red_token("record-exceeds-budget",
                             "record is larger than the token budget");
        }
        if (!out.samples.empty() && tokens > config_.max_batch_tokens - used) break;
        if (config_.max_records_per_batch != 0 &&
            out.samples.size() >= config_.max_records_per_batch) {
            break;
        }
        PackedSample sample;
        sample.record_id = meta.record_id;
        sample.ordinal = meta.ordinal;
        sample.prompt_tokens = meta.prompt_tokens;
        sample.response_tokens = meta.response_tokens;
        sample.batch_offset = used;
        out.samples.push_back(std::move(sample));
        if (meta.prompt_tokens != 0) {
            out.mask_runs.push_back(MaskRun{MaskKind::Prompt, meta.prompt_tokens});
        }
        if (meta.response_tokens != 0) {
            out.mask_runs.push_back(MaskRun{MaskKind::Response, meta.response_tokens});
        }
        out.prompt_tokens += meta.prompt_tokens;
        out.response_tokens += meta.response_tokens;
        used += tokens;
        ++position_;
    }
    out.token_count = used;
    if (config_.pad_to_budget && used < config_.max_batch_tokens) {
        out.pad_tokens = config_.max_batch_tokens - used;
        out.mask_runs.push_back(MaskRun{MaskKind::Pad, out.pad_tokens});
    }
    out.batch_sha256 = sha256_hex(batch_descriptor(out));
    cursor_sha256_ = chain_add(cursor_sha256_, out.batch_sha256);
    ++batch_cursor_;
    return ok_token("batch");
}

Checkpoint BatchIterator::checkpoint() const {
    Checkpoint cp;
    cp.schema = checkpoint_schema();
    cp.epoch = config_.epoch;
    cp.shard_count = config_.shard_count;
    cp.shard_index = config_.shard_index;
    cp.seed = config_.seed;
    cp.curriculum = curriculum_mode_name(config_.mode);
    cp.max_batch_tokens = config_.max_batch_tokens;
    cp.max_records_per_batch = config_.max_records_per_batch;
    cp.pad_to_budget = config_.pad_to_budget;
    cp.batch_cursor = batch_cursor_;
    cp.record_cursor = position_;
    cp.cursor_sha256 = cursor_sha256_;
    cp.order_sha256 = order_sha256_;
    cp.index_sha256 = index_->index_sha256;
    cp.dataset_sha256 = index_->dataset_sha256;
    cp.checkpoint_sha256 = sha256_hex(checkpoint_body_json(cp));
    return cp;
}

StatusToken BatchIterator::resume(const Checkpoint & checkpoint) {
    if (checkpoint.schema != checkpoint_schema()) {
        return red_token("checkpoint-schema", "unexpected checkpoint schema");
    }
    if (checkpoint.checkpoint_sha256 != sha256_hex(checkpoint_body_json(checkpoint))) {
        return red_token("checkpoint-tamper", "checkpoint digest mismatch");
    }
    if (checkpoint.shard_count != config_.shard_count ||
        checkpoint.shard_index != config_.shard_index) {
        return red_token("checkpoint-mismatch", "shard selection differs");
    }
    if (checkpoint.seed != config_.seed) {
        return red_token("checkpoint-mismatch", "seed differs");
    }
    if (checkpoint.curriculum != curriculum_mode_name(config_.mode)) {
        return red_token("checkpoint-mismatch", "curriculum differs");
    }
    if (checkpoint.max_batch_tokens != config_.max_batch_tokens ||
        checkpoint.max_records_per_batch != config_.max_records_per_batch ||
        checkpoint.pad_to_budget != config_.pad_to_budget ||
        checkpoint.epoch != config_.epoch) {
        return red_token("checkpoint-mismatch", "iterator configuration differs");
    }
    if (checkpoint.order_sha256 != order_sha256_) {
        return red_token("checkpoint-mismatch", "curriculum order differs");
    }
    if (checkpoint.index_sha256 != index_->index_sha256) {
        return red_token("checkpoint-mismatch", "dataset index differs");
    }
    if (checkpoint.dataset_sha256 != index_->dataset_sha256) {
        return red_token("checkpoint-mismatch", "dataset digest differs");
    }

    cursor_sha256_ = initial_cursor();
    batch_cursor_ = 0;
    position_ = 0;
    finished_ = false;
    while (batch_cursor_ < checkpoint.batch_cursor) {
        PackedBatch discarded;
        StatusToken token = next(discarded);
        if (!token.ok()) {
            return red_token("checkpoint-beyond-end", "batch stream ended before cursor");
        }
    }
    if (cursor_sha256_ != checkpoint.cursor_sha256) {
        return red_token("checkpoint-cursor-mismatch", "cursor digest differs");
    }
    if (position_ != checkpoint.record_cursor) {
        return red_token("checkpoint-record-mismatch", "record cursor differs");
    }
    return ok_token("resumed");
}

} // namespace curriculum
} // namespace cyber_llama
