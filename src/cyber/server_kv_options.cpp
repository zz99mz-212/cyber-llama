// Clean-room deterministic server/request KV-compression configuration
// adapter (R257). Classical C++17 standard-library control-plane prototype.
// No codec is executed and no model/runtime state is touched.

#include "cyber_llama/server_kv_options.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace cyber_llama {
namespace serverkv {

namespace {

// -----------------------------------------------------------------------------
// Small deterministic string helpers
// -----------------------------------------------------------------------------

std::string ascii_lower(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string ascii_upper(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_copy(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool has_control_chars(const std::string & s) {
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7fu) return true;
    }
    return false;
}

bool is_pow2_u32(uint32_t v) {
    return v != 0u && (v & (v - 1u)) == 0u;
}

bool contains_ci(const std::string & lower, const char * needle) {
    return lower.find(needle) != std::string::npos;
}

bool key_looks_secret(const std::string & normalized_key) {
    const std::string k = ascii_lower(normalized_key);
    return contains_ci(k, "secret") || contains_ci(k, "password") ||
           contains_ci(k, "passwd") || contains_ci(k, "api_key") ||
           contains_ci(k, "apikey") || contains_ci(k, "credential") ||
           contains_ci(k, "private_key") || contains_ci(k, "authorization") ||
           contains_ci(k, "access_key");
}

bool value_looks_secret(const std::string & raw) {
    const std::string v = ascii_lower(raw);
    return contains_ci(v, "sk-") || contains_ci(v, "ghp_") ||
           contains_ci(v, "github_pat_") || contains_ci(v, "akia") ||
           contains_ci(v, "xoxb-") || contains_ci(v, "begin private key") ||
           contains_ci(v, "-----begin") || contains_ci(v, "bearer ") ||
           contains_ci(v, "password=") || contains_ci(v, "passwd=") ||
           contains_ci(v, "api_key=") || contains_ci(v, "apikey=") ||
           contains_ci(v, "secret=") || contains_ci(v, "token=");
}

bool env_suffix_looks_secret(const std::string & upper_suffix) {
    const std::string s = ascii_lower(upper_suffix);
    return s == "key" || contains_ci(s, "secret") || contains_ci(s, "password") ||
           contains_ci(s, "passwd") || contains_ci(s, "api_key") ||
           contains_ci(s, "apikey") || contains_ci(s, "token") ||
           contains_ci(s, "auth") || contains_ci(s, "credential") ||
           contains_ci(s, "private_key") || contains_ci(s, "access_key");
}

std::string format_double(double v) {
    if (v == 0.0) v = 0.0; // normalize -0.0
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(17) << v;
    return os.str();
}

std::string format_float(float v) {
    if (v == 0.0f) v = 0.0f;
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(9) << v;
    return os.str();
}

std::string join_codecs(const std::vector<Codec> & stack) {
    if (stack.empty()) return "-";
    std::string out;
    for (size_t i = 0; i < stack.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += codec_name(stack[i]);
    }
    return out;
}

std::string join_salience(const std::vector<float> & salience) {
    if (salience.empty()) return "-";
    std::string out;
    for (size_t i = 0; i < salience.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += format_float(salience[i]);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (clean-room, lowercase hex)
// -----------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        bitlen_ = 0;
        buflen_ = 0;
    }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0) return;
        for (size_t i = 0; i < len; ++i) {
            buffer_[buflen_++] = data[i];
            if (buflen_ == 64u) {
                transform(buffer_);
                bitlen_ += 512u;
                buflen_ = 0;
            }
        }
    }

    void final(uint8_t out[32]) {
        size_t i = buflen_;
        if (buflen_ < 56u) {
            buffer_[i++] = 0x80u;
            while (i < 56u) buffer_[i++] = 0u;
        } else {
            buffer_[i++] = 0x80u;
            while (i < 64u) buffer_[i++] = 0u;
            transform(buffer_);
            std::memset(buffer_, 0, 56u);
        }
        bitlen_ += static_cast<uint64_t>(buflen_) * 8u;
        for (int j = 0; j < 8; ++j) {
            buffer_[63 - j] = static_cast<uint8_t>((bitlen_ >> (8 * j)) & 0xffu);
        }
        transform(buffer_);
        for (int j = 0; j < 8; ++j) {
            out[4 * j + 0] = static_cast<uint8_t>((state_[j] >> 24) & 0xffu);
            out[4 * j + 1] = static_cast<uint8_t>((state_[j] >> 16) & 0xffu);
            out[4 * j + 2] = static_cast<uint8_t>((state_[j] >> 8) & 0xffu);
            out[4 * j + 3] = static_cast<uint8_t>(state_[j] & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    static uint32_t ch(uint32_t x, uint32_t y, uint32_t z) {
        return (x & y) ^ (~x & z);
    }

    static uint32_t maj(uint32_t x, uint32_t y, uint32_t z) {
        return (x & y) ^ (x & z) ^ (y & z);
    }

    static uint32_t big_sigma0(uint32_t x) {
        return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22);
    }

    static uint32_t big_sigma1(uint32_t x) {
        return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25);
    }

    static uint32_t small_sigma0(uint32_t x) {
        return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
    }

    static uint32_t small_sigma1(uint32_t x) {
        return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10);
    }

    void transform(const uint8_t block[64]) {
        static const uint32_t K[64] = {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            w[i] = small_sigma1(w[i - 2]) + w[i - 7] +
                   small_sigma0(w[i - 15]) + w[i - 16];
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
            const uint32_t t1 = h + big_sigma1(e) + ch(e, f, g) + K[i] + w[i];
            const uint32_t t2 = big_sigma0(a) + maj(a, b, c);
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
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
    uint64_t bitlen_ = 0;
    uint8_t buffer_[64];
    size_t buflen_ = 0;
};

// -----------------------------------------------------------------------------
// Value parsers
// -----------------------------------------------------------------------------

StatusCode parse_bool_value(const std::string & raw, bool & out) {
    const std::string v = ascii_lower(trim_copy(raw));
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        out = true;
        return StatusCode::Ok;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        out = false;
        return StatusCode::Ok;
    }
    return StatusCode::InvalidValue;
}

StatusCode parse_u32_value(const std::string & raw, uint32_t & out) {
    const std::string v = trim_copy(raw);
    if (v.empty()) return StatusCode::InvalidValue;
    size_t i = 0;
    if (v[i] == '-') return StatusCode::OutOfRange;
    if (v[i] == '+') ++i;
    if (i >= v.size()) return StatusCode::InvalidValue;
    for (size_t j = i; j < v.size(); ++j) {
        if (!std::isdigit(static_cast<unsigned char>(v[j]))) {
            return StatusCode::InvalidValue;
        }
    }
    errno = 0;
    char * end = nullptr;
    const unsigned long long parsed = std::strtoull(v.c_str() + i, &end, 10);
    if (end == nullptr || *end != '\0') return StatusCode::InvalidValue;
    if (errno == ERANGE || parsed > std::numeric_limits<uint32_t>::max()) {
        return StatusCode::OverBudget;
    }
    out = static_cast<uint32_t>(parsed);
    return StatusCode::Ok;
}

StatusCode parse_mixedprec_allocator_value(const std::string & raw, uint32_t & out) {
    const std::string v = ascii_lower(trim_copy(raw));
    if (v.empty()) return StatusCode::InvalidValue;
    if (v == "legacy" || v == "greedy" || v == "legacy_greedy" ||
        v == "legacy-greedy") {
        out = 0u;
        return StatusCode::Ok;
    }
    if (v == "refine" || v == "downgrade" || v == "greedy_refine" ||
        v == "greedy-refine" || v == "downgrade_refine" ||
        v == "downgrade-refine") {
        out = 1u;
        return StatusCode::Ok;
    }
    return parse_u32_value(v, out);
}

StatusCode parse_double_value(const std::string & raw, double & out) {
    const std::string v = trim_copy(raw);
    if (v.empty()) return StatusCode::InvalidValue;
    errno = 0;
    char * end = nullptr;
    const double parsed = std::strtod(v.c_str(), &end);
    if (end == nullptr || *end != '\0') return StatusCode::InvalidValue;
    if (!std::isfinite(parsed)) return StatusCode::NonFinite;
    if (errno == ERANGE && parsed == 0.0) return StatusCode::InvalidValue;
    out = parsed;
    return StatusCode::Ok;
}

StatusCode parse_salience_value(const std::string & raw, std::vector<float> & out) {
    std::string v = trim_copy(raw);
    const std::string lower = ascii_lower(v);
    if (v.empty() || lower == "off" || lower == "none" || lower == "disabled" ||
        v == "[]") {
        out.clear();
        return StatusCode::Ok;
    }
    if (v.front() == '[' && v.back() == ']') {
        v = trim_copy(v.substr(1, v.size() - 2));
        if (v.empty()) {
            out.clear();
            return StatusCode::Ok;
        }
    }
    std::vector<float> result;
    size_t start = 0;
    while (start <= v.size()) {
        size_t comma = v.find(',', start);
        if (comma == std::string::npos) comma = v.size();
        const std::string token = trim_copy(v.substr(start, comma - start));
        if (token.empty()) return StatusCode::InvalidValue;
        double d = 0.0;
        const StatusCode st = parse_double_value(token, d);
        if (st != StatusCode::Ok) return st;
        if (!std::isfinite(d) || std::fabs(d) > static_cast<double>(FLT_MAX)) {
            return StatusCode::OutOfRange;
        }
        result.push_back(static_cast<float>(d));
        if (comma == v.size()) break;
        start = comma + 1;
    }
    out = result;
    return StatusCode::Ok;
}

StatusCode parse_stack_value(const std::string & raw, std::vector<std::string> & out) {
    std::string v = trim_copy(raw);
    if (v.size() >= 2 && v.front() == '[' && v.back() == ']') {
        v = trim_copy(v.substr(1, v.size() - 2));
    }
    if (v.empty()) {
        out.clear();
        return StatusCode::Ok;
    }
    std::vector<std::string> result;
    size_t start = 0;
    while (start <= v.size()) {
        size_t comma = v.find(',', start);
        if (comma == std::string::npos) comma = v.size();
        const std::string token = trim_copy(v.substr(start, comma - start));
        if (token.empty()) return StatusCode::InvalidValue;
        for (unsigned char c : token) {
            if (!(std::isalnum(c) || c == '_' || c == '-')) {
                return StatusCode::InvalidValue;
            }
        }
        result.push_back(ascii_lower(token));
        if (comma == v.size()) break;
        start = comma + 1;
    }
    out = result;
    return StatusCode::Ok;
}

std::string normalize_option_key(const std::string & raw_key) {
    std::string k = ascii_lower(trim_copy(raw_key));
    for (char & c : k) {
        if (c == '-') c = '_';
    }
    if (k == "max_relative_error" || k == "max_rel_error") return "error_budget";
    if (k == "block_size") return "block";
    if (k == "use_qjl") return "qjl";
    if (k == "qjl_m") return "qjl_projections";
    if (k == "protect_pinned") return "pinned";
    if (k == "salience_weights") return "salience";
    if (k == "kvmp_wire_version") return "mixedprec_wire_version";
    if (k == "kvmp_compact_metadata") return "mixedprec_compact_metadata";
    if (k == "kvmp_allow_w10") return "mixedprec_allow_w10";
    if (k == "kvmp_allow_w12") return "mixedprec_allow_w12";
    if (k == "kvmp_allow_w16") return "mixedprec_allow_w16";
    if (k == "kvmp_allocator") return "mixedprec_allocator";
    return k;
}

StatusCode apply_option(RawKvOptions & opts,
                        const std::string & raw_key,
                        const std::string & raw_value) {
    const std::string key = normalize_option_key(raw_key);
    if (key.empty()) return StatusCode::MalformedConfig;
    for (unsigned char c : key) {
        if (!(std::isalnum(c) || c == '_')) return StatusCode::MalformedConfig;
    }
    if (key_looks_secret(key)) return StatusCode::SecretDetected;

    std::string value = trim_copy(raw_value);
    if (has_control_chars(raw_key) || has_control_chars(raw_value)) {
        return StatusCode::MalformedConfig;
    }
    if (raw_value.size() > kMaxOptionValueBytes) return StatusCode::OverBudget;
    if (value_looks_secret(raw_value)) return StatusCode::SecretDetected;

    if (key == "codec") {
        if (opts.codec.has_value()) return StatusCode::DuplicateOption;
        if (value.empty()) return StatusCode::InvalidValue;
        for (unsigned char c : value) {
            if (!(std::isalnum(c) || c == '_' || c == '-')) {
                return StatusCode::InvalidValue;
            }
        }
        opts.codec = value;
        return StatusCode::Ok;
    }
    if (key == "bits") {
        if (opts.bits.has_value()) return StatusCode::DuplicateOption;
        uint32_t v = 0;
        const StatusCode st = parse_u32_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.bits = v;
        return StatusCode::Ok;
    }
    if (key == "rank") {
        if (opts.rank.has_value()) return StatusCode::DuplicateOption;
        uint32_t v = 0;
        const StatusCode st = parse_u32_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.rank = v;
        return StatusCode::Ok;
    }
    if (key == "block") {
        if (opts.block.has_value()) return StatusCode::DuplicateOption;
        uint32_t v = 0;
        const StatusCode st = parse_u32_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.block = v;
        return StatusCode::Ok;
    }
    if (key == "qjl") {
        if (opts.qjl.has_value()) return StatusCode::DuplicateOption;
        bool v = false;
        const StatusCode st = parse_bool_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.qjl = v;
        return StatusCode::Ok;
    }
    if (key == "qjl_projections") {
        if (opts.qjl_projections.has_value()) return StatusCode::DuplicateOption;
        uint32_t v = 0;
        const StatusCode st = parse_u32_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.qjl_projections = v;
        return StatusCode::Ok;
    }
    if (key == "error_budget") {
        if (opts.error_budget.has_value()) return StatusCode::DuplicateOption;
        double v = 0.0;
        const StatusCode st = parse_double_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.error_budget = v;
        return StatusCode::Ok;
    }
    if (key == "fallback") {
        if (opts.fallback.has_value()) return StatusCode::DuplicateOption;
        bool v = false;
        const StatusCode st = parse_bool_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.fallback = v;
        return StatusCode::Ok;
    }
    if (key == "pinned") {
        if (opts.pinned.has_value()) return StatusCode::DuplicateOption;
        bool v = false;
        const StatusCode st = parse_bool_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.pinned = v;
        return StatusCode::Ok;
    }
    if (key == "salience") {
        if (opts.salience.has_value()) return StatusCode::DuplicateOption;
        std::vector<float> v;
        const StatusCode st = parse_salience_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.salience = v;
        return StatusCode::Ok;
    }
    if (key == "min_compression_ratio") {
        if (opts.min_compression_ratio.has_value()) return StatusCode::DuplicateOption;
        double v = 0.0;
        const StatusCode st = parse_double_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.min_compression_ratio = v;
        return StatusCode::Ok;
    }
    if (key == "min_tokens") {
        if (opts.min_tokens.has_value()) return StatusCode::DuplicateOption;
        uint32_t v = 0;
        const StatusCode st = parse_u32_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.min_tokens = v;
        return StatusCode::Ok;
    }
    if (key == "min_dim") {
        if (opts.min_dim.has_value()) return StatusCode::DuplicateOption;
        uint32_t v = 0;
        const StatusCode st = parse_u32_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.min_dim = v;
        return StatusCode::Ok;
    }
    if (key == "rank_adaptive") {
        if (opts.rank_adaptive.has_value()) return StatusCode::DuplicateOption;
        bool v = false;
        const StatusCode st = parse_bool_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.rank_adaptive = v;
        return StatusCode::Ok;
    }
    if (key == "stack") {
        if (opts.stack.has_value()) return StatusCode::DuplicateOption;
        std::vector<std::string> v;
        const StatusCode st = parse_stack_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.stack = v;
        return StatusCode::Ok;
    }
    if (key == "mixedprec_wire_version") {
        if (opts.mixedprec_wire_version.has_value()) return StatusCode::DuplicateOption;
        uint32_t v = 0;
        const StatusCode st = parse_u32_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.mixedprec_wire_version = v;
        return StatusCode::Ok;
    }
    if (key == "mixedprec_compact_metadata") {
        if (opts.mixedprec_compact_metadata.has_value()) {
            return StatusCode::DuplicateOption;
        }
        bool v = false;
        const StatusCode st = parse_bool_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.mixedprec_compact_metadata = v;
        return StatusCode::Ok;
    }
    if (key == "mixedprec_allow_w10") {
        if (opts.mixedprec_allow_w10.has_value()) {
            return StatusCode::DuplicateOption;
        }
        bool v = false;
        const StatusCode st = parse_bool_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.mixedprec_allow_w10 = v;
        return StatusCode::Ok;
    }
    if (key == "mixedprec_allow_w12") {
        if (opts.mixedprec_allow_w12.has_value()) {
            return StatusCode::DuplicateOption;
        }
        bool v = false;
        const StatusCode st = parse_bool_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.mixedprec_allow_w12 = v;
        return StatusCode::Ok;
    }
    if (key == "mixedprec_allow_w16") {
        if (opts.mixedprec_allow_w16.has_value()) {
            return StatusCode::DuplicateOption;
        }
        bool v = false;
        const StatusCode st = parse_bool_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.mixedprec_allow_w16 = v;
        return StatusCode::Ok;
    }
    if (key == "mixedprec_allocator") {
        if (opts.mixedprec_allocator.has_value()) return StatusCode::DuplicateOption;
        uint32_t v = 0;
        const StatusCode st = parse_mixedprec_allocator_value(value, v);
        if (st != StatusCode::Ok) return st;
        opts.mixedprec_allocator = v;
        return StatusCode::Ok;
    }
    return StatusCode::UnknownOption;
}

// Return value is field key for known env suffixes; "?secret" / "?unknown".
std::string env_suffix_to_key(const std::string & upper_suffix) {
    if (upper_suffix == "CODEC") return "codec";
    if (upper_suffix == "BITS") return "bits";
    if (upper_suffix == "RANK") return "rank";
    if (upper_suffix == "BLOCK" || upper_suffix == "BLOCK_SIZE") return "block";
    if (upper_suffix == "QJL" || upper_suffix == "USE_QJL") return "qjl";
    if (upper_suffix == "QJL_PROJECTIONS" || upper_suffix == "QJL_M") return "qjl_projections";
    if (upper_suffix == "ERROR_BUDGET" || upper_suffix == "MAX_RELATIVE_ERROR" ||
        upper_suffix == "MAX_REL_ERROR") return "error_budget";
    if (upper_suffix == "FALLBACK") return "fallback";
    if (upper_suffix == "PINNED" || upper_suffix == "PROTECT_PINNED") return "pinned";
    if (upper_suffix == "SALIENCE" || upper_suffix == "SALIENCE_WEIGHTS") return "salience";
    if (upper_suffix == "MIN_COMPRESSION_RATIO") return "min_compression_ratio";
    if (upper_suffix == "MIN_TOKENS") return "min_tokens";
    if (upper_suffix == "MIN_DIM") return "min_dim";
    if (upper_suffix == "RANK_ADAPTIVE") return "rank_adaptive";
    if (upper_suffix == "STACK") return "stack";
    if (upper_suffix == "MIXEDPREC_WIRE_VERSION" ||
        upper_suffix == "KVMP_WIRE_VERSION") return "mixedprec_wire_version";
    if (upper_suffix == "MIXEDPREC_COMPACT_METADATA" ||
        upper_suffix == "KVMP_COMPACT_METADATA") return "mixedprec_compact_metadata";
    if (upper_suffix == "MIXEDPREC_ALLOW_W10" ||
        upper_suffix == "KVMP_ALLOW_W10") return "mixedprec_allow_w10";
    if (upper_suffix == "MIXEDPREC_ALLOW_W12" ||
        upper_suffix == "KVMP_ALLOW_W12") return "mixedprec_allow_w12";
    if (upper_suffix == "MIXEDPREC_ALLOW_W16" ||
        upper_suffix == "KVMP_ALLOW_W16") return "mixedprec_allow_w16";
    if (upper_suffix == "MIXEDPREC_ALLOCATOR" ||
        upper_suffix == "KVMP_ALLOCATOR") return "mixedprec_allocator";
    if (env_suffix_looks_secret(upper_suffix)) return "?secret";
    return "?unknown";
}

bool env_value_is_safe(const std::string & value) {
    for (unsigned char c : value) {
        if (c < 0x20u || c == 0x7fu) return false;
        if (std::isalnum(c)) continue;
        if (c == '_' || c == '-' || c == '+' || c == '.' || c == ',') continue;
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Flat JSON object parser (scalar / scalar-array values only)
// -----------------------------------------------------------------------------

StatusCode json_parse_string(const std::string & text, size_t & pos, std::string & out) {
    if (pos >= text.size() || text[pos] != '"') return StatusCode::MalformedConfig;
    ++pos;
    out.clear();
    while (pos < text.size()) {
        char c = text[pos++];
        if (c == '"') return StatusCode::Ok;
        if (static_cast<unsigned char>(c) < 0x20u) return StatusCode::MalformedConfig;
        if (c == '\\') {
            if (pos >= text.size()) return StatusCode::MalformedConfig;
            char e = text[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > text.size()) return StatusCode::MalformedConfig;
                    unsigned code = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = text[pos + static_cast<size_t>(i)];
                        unsigned d = 0;
                        if (h >= '0' && h <= '9') d = static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') d = static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') d = static_cast<unsigned>(h - 'A' + 10);
                        else return StatusCode::MalformedConfig;
                        code = (code << 4) | d;
                    }
                    pos += 4;
                    if (code == 0u || code > 0x7fu) return StatusCode::InvalidValue;
                    out.push_back(static_cast<char>(code));
                    break;
                }
                default: return StatusCode::MalformedConfig;
            }
        } else {
            out.push_back(c);
        }
    }
    return StatusCode::MalformedConfig;
}

void json_skip_ws(const std::string & text, size_t & pos) {
    while (pos < text.size() &&
           (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
        ++pos;
    }
}

StatusCode json_parse_scalar(const std::string & text, size_t & pos, std::string & out) {
    json_skip_ws(text, pos);
    if (pos >= text.size()) return StatusCode::MalformedConfig;
    if (text[pos] == '"') {
        return json_parse_string(text, pos, out);
    }
    if (text[pos] == '{' || text[pos] == '[') return StatusCode::MalformedConfig;
    const size_t start = pos;
    if (text.compare(pos, 4, "true") == 0) {
        out = "true";
        pos += 4;
        return StatusCode::Ok;
    }
    if (text.compare(pos, 5, "false") == 0) {
        out = "false";
        pos += 5;
        return StatusCode::Ok;
    }
    if (text.compare(pos, 4, "null") == 0) return StatusCode::MalformedConfig;
    if (text[pos] == '-' ) ++pos;
    if (pos >= text.size() || !std::isdigit(static_cast<unsigned char>(text[pos]))) {
        return StatusCode::MalformedConfig;
    }
    while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) ++pos;
    if (pos < text.size() && text[pos] == '.') {
        ++pos;
        if (pos >= text.size() || !std::isdigit(static_cast<unsigned char>(text[pos]))) {
            return StatusCode::MalformedConfig;
        }
        while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) ++pos;
    }
    if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
        ++pos;
        if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) ++pos;
        if (pos >= text.size() || !std::isdigit(static_cast<unsigned char>(text[pos]))) {
            return StatusCode::MalformedConfig;
        }
        while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) ++pos;
    }
    out = text.substr(start, pos - start);
    return StatusCode::Ok;
}

ParseResult parse_flat_json(const std::string & text) {
    ParseResult result;
    size_t pos = 0;
    json_skip_ws(text, pos);
    if (pos >= text.size() || text[pos] != '{') {
        result.status = StatusCode::MalformedConfig;
        result.reason = status_reason(result.status);
        return result;
    }
    ++pos;
    json_skip_ws(text, pos);
    uint32_t count = 0;
    if (pos < text.size() && text[pos] == '}') {
        ++pos;
    } else {
        while (true) {
            json_skip_ws(text, pos);
            std::string key;
            StatusCode st = json_parse_string(text, pos, key);
            if (st != StatusCode::Ok) {
                result.status = st;
                result.reason = status_reason(st);
                return result;
            }
            if (++count > kMaxOptionsPerLayer) {
                result.status = StatusCode::OverBudget;
                result.reason = status_reason(result.status);
                return result;
            }
            json_skip_ws(text, pos);
            if (pos >= text.size() || text[pos] != ':') {
                result.status = StatusCode::MalformedConfig;
                result.reason = status_reason(result.status);
                return result;
            }
            ++pos;
            json_skip_ws(text, pos);
            std::string value;
            if (pos < text.size() && text[pos] == '[') {
                ++pos;
                json_skip_ws(text, pos);
                value.clear();
                bool first = true;
                if (pos < text.size() && text[pos] == ']') {
                    ++pos;
                } else {
                    while (true) {
                        std::string elem;
                        st = json_parse_scalar(text, pos, elem);
                        if (st != StatusCode::Ok) {
                            result.status = st;
                            result.reason = status_reason(st);
                            return result;
                        }
                        if (elem.find(',') != std::string::npos) {
                            result.status = StatusCode::InvalidValue;
                            result.reason = status_reason(result.status);
                            return result;
                        }
                        if (!first) value.push_back(',');
                        value += elem;
                        first = false;
                        json_skip_ws(text, pos);
                        if (pos < text.size() && text[pos] == ',') {
                            ++pos;
                            continue;
                        }
                        if (pos < text.size() && text[pos] == ']') {
                            ++pos;
                            break;
                        }
                        result.status = StatusCode::MalformedConfig;
                        result.reason = status_reason(result.status);
                        return result;
                    }
                }
            } else {
                st = json_parse_scalar(text, pos, value);
                if (st != StatusCode::Ok) {
                    result.status = st;
                    result.reason = status_reason(st);
                    return result;
                }
            }
            st = apply_option(result.options, key, value);
            if (st != StatusCode::Ok) {
                result.status = st;
                result.reason = status_reason(st);
                return result;
            }
            json_skip_ws(text, pos);
            if (pos < text.size() && text[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < text.size() && text[pos] == '}') {
                ++pos;
                break;
            }
            result.status = StatusCode::MalformedConfig;
            result.reason = status_reason(result.status);
            return result;
        }
    }
    json_skip_ws(text, pos);
    if (pos != text.size()) {
        result.status = StatusCode::MalformedConfig;
        result.reason = status_reason(result.status);
        return result;
    }
    result.status = StatusCode::Ok;
    result.reason = "OK";
    return result;
}

// -----------------------------------------------------------------------------
// Defaults, stack parsing and effective validation
// -----------------------------------------------------------------------------

ResolvedKvConfig defaults_for(Codec codec) {
    ResolvedKvConfig cfg;
    cfg.codec = codec;
    cfg.pinned = true;
    cfg.min_compression_ratio = 1.05;
    cfg.min_tokens = 1;
    cfg.min_dim = 1;
    switch (codec) {
        case Codec::None:
            cfg.min_compression_ratio = 1.0;
            break;
        case Codec::Lossless:
        case Codec::Ckv2:
            break;
        case Codec::Mps:
            cfg.rank = 8;
            cfg.error_budget = 0.05;
            cfg.fallback = false;
            break;
        case Codec::Kvec:
            cfg.bits = 8;
            cfg.block = 32;
            cfg.error_budget = 0.05;
            cfg.fallback = false;
            break;
        case Codec::Kvql:
            cfg.bits = 8;
            cfg.block = 32;
            cfg.error_budget = 0.05;
            cfg.fallback = false;
            break;
        case Codec::Astr:
            cfg.bits = 8;
            cfg.rank = 16;
            cfg.block = 0;
            cfg.error_budget = 0.05;
            cfg.fallback = true;
            break;
        case Codec::Shard:
            cfg.bits = 4;
            cfg.rank = 8;
            cfg.block = 32;
            cfg.error_budget = 0.05;
            cfg.fallback = true;
            break;
        case Codec::Lattice:
            cfg.bits = 6;
            cfg.block = 64;
            cfg.error_budget = 0.05;
            cfg.fallback = true;
            break;
        case Codec::Dictionary:
            cfg.bits = 8;
            cfg.rank = 8;
            cfg.error_budget = 0.05;
            cfg.fallback = true;
            break;
        case Codec::Pq:
            cfg.bits = 4;
            cfg.error_budget = 0.05;
            cfg.fallback = true;
            break;
        case Codec::Tt:
            cfg.bits = 8;
            cfg.rank = 16;
            cfg.error_budget = 0.05;
            cfg.fallback = false;
            break;
        case Codec::Autoencoder:
            cfg.bits = 0;
            cfg.rank = 0;
            cfg.error_budget = 0.05;
            cfg.fallback = true;
            break;
        case Codec::Mixed:
        case Codec::Stack:
            cfg.bits = 8;
            cfg.rank = 8;
            cfg.block = 32;
            cfg.error_budget = 0.05;
            cfg.fallback = true;
            break;
        case Codec::Rotentropy:
            cfg.bits = 8;
            cfg.rank = 0;
            cfg.block = 32;
            cfg.error_budget = 0.05;
            cfg.fallback = false;
            break;
        case Codec::Mixedprec:
            cfg.bits = 0;
            cfg.rank = 0;
            cfg.block = 64;
            cfg.error_budget = 0.05;
            cfg.fallback = false;
            break;
    }
    return cfg;
}

StatusCode parse_stack_codecs(const std::vector<std::string> & names,
                              std::vector<Codec> & out) {
    out.clear();
    for (const std::string & name : names) {
        if (value_looks_secret(name) || has_control_chars(name)) {
            return StatusCode::SecretDetected;
        }
        // strip a legacy-style suffix alias handled by parse_codec_name
        Codec c = Codec::Ckv2;
        if (!parse_codec_name(name, c)) return StatusCode::UnsupportedCodec;
        if (c == Codec::None || c == Codec::Mixed || c == Codec::Stack) {
            return StatusCode::Conflict;
        }
        out.push_back(c);
    }
    return StatusCode::Ok;
}

bool stack_has_duplicates(const std::vector<Codec> & stack) {
    for (size_t i = 0; i < stack.size(); ++i) {
        for (size_t j = i + 1; j < stack.size(); ++j) {
            if (stack[i] == stack[j]) return true;
        }
    }
    return false;
}

bool is_noncomposite_lossy(Codec c) {
    switch (c) {
        case Codec::Mps:
        case Codec::Kvec:
        case Codec::Kvql:
        case Codec::Astr:
        case Codec::Shard:
        case Codec::Lattice:
        case Codec::Dictionary:
        case Codec::Pq:
        case Codec::Tt:
        case Codec::Autoencoder:
        case Codec::Rotentropy:
        case Codec::Mixedprec:
            return true;
        default:
            return false;
    }
}

StatusCode validate_resolved_core(const ResolvedKvConfig & cfg) {
    // Unknown enum values are rejected first.
    bool known = false;
    for (int i = 0; i <= static_cast<int>(Codec::Mixedprec); ++i) {
        if (static_cast<int>(cfg.codec) == i) {
            known = true;
            break;
        }
    }
    if (!known) return StatusCode::InvalidArgument;

    // Generic numeric bounds.
    if (!std::isfinite(cfg.error_budget)) return StatusCode::NonFinite;
    if (cfg.error_budget < 0.0) return StatusCode::OutOfRange;
    if (cfg.error_budget > kMaxErrorBudget) return StatusCode::OverBudget;

    if (!std::isfinite(cfg.min_compression_ratio)) return StatusCode::NonFinite;
    if (cfg.min_compression_ratio < kMinCompressionRatio) return StatusCode::OutOfRange;
    if (cfg.min_compression_ratio > kMaxCompressionRatio) return StatusCode::OverBudget;

    if (cfg.min_tokens == 0u) return StatusCode::OutOfRange;
    if (cfg.min_tokens > kMaxMinTokensDim) return StatusCode::OverBudget;
    if (cfg.min_dim == 0u) return StatusCode::OutOfRange;
    if (cfg.min_dim > kMaxMinTokensDim) return StatusCode::OverBudget;

    if (cfg.bits > kMaxBits) return StatusCode::OverBudget;
    if (cfg.rank > kMaxRank) return StatusCode::OverBudget;
    if (cfg.block > kMaxBlockSize) return StatusCode::OverBudget;
    if (cfg.qjl_projections > kMaxQjlProjections) return StatusCode::OverBudget;

    if (cfg.mixedprec_wire_version < kMinMixedprecWireVersion ||
        cfg.mixedprec_wire_version > kMaxMixedprecWireVersion) {
        return StatusCode::OutOfRange;
    }
    if (cfg.mixedprec_allocator > kMaxMixedprecAllocator) {
        return StatusCode::OutOfRange;
    }

    if (cfg.salience.size() > kMaxSalienceEntries) return StatusCode::OverBudget;
    for (float w : cfg.salience) {
        if (!std::isfinite(w)) return StatusCode::NonFinite;
        if (!(w > 0.0f)) return StatusCode::OutOfRange;
    }

    const bool lossy = codec_is_lossy(cfg.codec);
    const bool composite = cfg.codec == Codec::Mixed || cfg.codec == Codec::Stack;

    // KVMP v2 fields are only meaningful for the mixedprec codec; any
    // non-default field on another codec is a conflict (explicit defaults
    // remain inert and content-identical).
    const bool mixedprec_nondefault =
        cfg.mixedprec_wire_version != kMinMixedprecWireVersion ||
        cfg.mixedprec_compact_metadata || cfg.mixedprec_allow_w10 ||
        cfg.mixedprec_allow_w12 || cfg.mixedprec_allow_w16 ||
        cfg.mixedprec_allocator != 0u;
    if (cfg.codec != Codec::Mixedprec && mixedprec_nondefault) {
        return StatusCode::Conflict;
    }

    if (!composite) {
        if (!cfg.stack.empty()) return StatusCode::Conflict;
    }
    if (cfg.rank_adaptive && cfg.codec != Codec::Mps) return StatusCode::Conflict;

    if (!composite &&
        (cfg.codec != Codec::Astr && cfg.codec != Codec::Shard) &&
        !cfg.salience.empty()) {
        return StatusCode::Conflict;
    }
    if (!composite &&
        (cfg.codec != Codec::Shard) &&
        (cfg.use_qjl || cfg.qjl_projections != 0u)) {
        return StatusCode::Conflict;
    }
    if (composite || cfg.codec == Codec::Shard) {
        if (cfg.use_qjl) {
            if (cfg.qjl_projections == 0u) return StatusCode::Conflict;
        } else if (cfg.qjl_projections != 0u) {
            return StatusCode::Conflict;
        }
    }

    switch (cfg.codec) {
        case Codec::None:
        case Codec::Lossless:
        case Codec::Ckv2:
            if (cfg.bits != 0u || cfg.rank != 0u || cfg.block != 0u ||
                cfg.use_qjl || cfg.qjl_projections != 0u || !cfg.salience.empty() ||
                !cfg.stack.empty() || cfg.rank_adaptive ||
                cfg.error_budget != 0.0 || cfg.fallback) {
                return StatusCode::Conflict;
            }
            break;
        case Codec::Mps:
            if (cfg.bits != 0u || cfg.block != 0u) return StatusCode::Conflict;
            if (cfg.rank == 0u) return StatusCode::OutOfRange;
            break;
        case Codec::Kvec:
            if (cfg.rank != 0u) return StatusCode::Conflict;
            if (cfg.bits < kMinBits || cfg.bits > kMaxBits) return StatusCode::OutOfRange;
            if (cfg.block == 0u) return StatusCode::OutOfRange;
            break;
        case Codec::Kvql:
            if (cfg.rank != 0u) return StatusCode::Conflict;
            if (cfg.bits < kMinBits || cfg.bits > kMaxBits) return StatusCode::OutOfRange;
            if (cfg.block == 0u) return StatusCode::OutOfRange;
            if (!is_pow2_u32(cfg.block)) return StatusCode::UnsupportedCombination;
            break;
        case Codec::Astr:
            if (cfg.bits < kMinBits || cfg.bits > 8u) return StatusCode::OutOfRange;
            if (cfg.rank == 0u || cfg.rank > 64u) return StatusCode::OutOfRange;
            if (cfg.block != 0u && cfg.block != 8u && cfg.block != 16u &&
                cfg.block != 32u && cfg.block != 64u) {
                return StatusCode::OutOfRange;
            }
            break;
        case Codec::Shard:
            if (cfg.bits < kMinBits || cfg.bits > 12u) return StatusCode::OutOfRange;
            if (cfg.rank == 0u || cfg.rank > 64u) return StatusCode::OutOfRange;
            if (cfg.block == 0u) return StatusCode::OutOfRange;
            break;
        case Codec::Lattice:
            if (cfg.rank != 0u) return StatusCode::Conflict;
            if (cfg.bits < kMinBits || cfg.bits > 12u) return StatusCode::OutOfRange;
            if (cfg.block < 8u || cfg.block > 512u) return StatusCode::OutOfRange;
            if (cfg.block % 8u != 0u || !is_pow2_u32(cfg.block)) {
                return StatusCode::UnsupportedCombination;
            }
            break;
        case Codec::Dictionary:
            if (cfg.block != 0u) return StatusCode::Conflict;
            if (cfg.bits < kMinBits || cfg.bits > 12u) return StatusCode::OutOfRange;
            if (cfg.rank == 0u || cfg.rank > 32u) return StatusCode::OutOfRange;
            break;
        case Codec::Pq:
            if (cfg.rank != 0u || cfg.block != 0u) return StatusCode::Conflict;
            if (cfg.bits < kMinBits || cfg.bits > 8u) return StatusCode::OutOfRange;
            break;
        case Codec::Tt:
            if (cfg.block != 0u) return StatusCode::Conflict;
            if (cfg.bits != 8u && cfg.bits != 16u) return StatusCode::OutOfRange;
            if (cfg.rank == 0u || cfg.rank > 64u) return StatusCode::OutOfRange;
            break;
        case Codec::Autoencoder:
            if (cfg.block != 0u) return StatusCode::Conflict;
            if (cfg.bits != 0u && cfg.bits != 4u && cfg.bits != 8u) {
                return StatusCode::OutOfRange;
            }
            break;
        case Codec::Mixed: {
            if (cfg.bits < kMinBits || cfg.bits > kMaxBits) return StatusCode::OutOfRange;
            if (cfg.rank == 0u) return StatusCode::OutOfRange;
            if (cfg.block == 0u) return StatusCode::OutOfRange;
            if (cfg.stack.size() < 2u) return StatusCode::Conflict;
            if (cfg.stack.size() > kMaxStackDepth) return StatusCode::OverBudget;
            if (stack_has_duplicates(cfg.stack)) return StatusCode::Conflict;
            for (Codec c : cfg.stack) {
                if (!is_noncomposite_lossy(c)) return StatusCode::Conflict;
            }
            break;
        }
        case Codec::Stack: {
            if (cfg.bits < kMinBits || cfg.bits > kMaxBits) return StatusCode::OutOfRange;
            if (cfg.rank == 0u) return StatusCode::OutOfRange;
            if (cfg.block == 0u) return StatusCode::OutOfRange;
            if (cfg.stack.empty()) return StatusCode::MissingRequired;
            if (cfg.stack.size() > kMaxStackDepth) return StatusCode::OverBudget;
            if (stack_has_duplicates(cfg.stack)) return StatusCode::Conflict;
            bool saw_lossy = false;
            bool saw_terminal_lossless = false;
            for (size_t i = 0; i < cfg.stack.size(); ++i) {
                const Codec c = cfg.stack[i];
                if (codec_is_lossy(c)) {
                    if (!is_noncomposite_lossy(c)) return StatusCode::Conflict;
                    if (saw_terminal_lossless) return StatusCode::Conflict;
                    saw_lossy = true;
                } else if (c == Codec::Lossless || c == Codec::Ckv2) {
                    if (i + 1u != cfg.stack.size()) return StatusCode::Conflict;
                    saw_terminal_lossless = true;
                } else {
                    return StatusCode::Conflict;
                }
            }
            if (!saw_lossy) return StatusCode::Conflict;
            if (saw_terminal_lossless && !cfg.fallback) return StatusCode::Conflict;
            break;
        }
        case Codec::Rotentropy:
            if (cfg.rank != 0u) return StatusCode::Conflict;
            if (cfg.bits < 2u || cfg.bits > 8u) return StatusCode::OutOfRange;
            if (cfg.block != 0u) {
                if (cfg.block < 2u || cfg.block > kMaxBlockSize) {
                    return StatusCode::OutOfRange;
                }
                if (!is_pow2_u32(cfg.block)) {
                    return StatusCode::UnsupportedCombination;
                }
            }
            break;
        case Codec::Mixedprec:
            if (cfg.bits != 0u || cfg.rank != 0u) return StatusCode::Conflict;
            if (cfg.block != 0u) {
                if (cfg.block < 8u || cfg.block > kMaxBlockSize) {
                    return StatusCode::OutOfRange;
                }
                if (!is_pow2_u32(cfg.block)) {
                    return StatusCode::UnsupportedCombination;
                }
            }
            if (cfg.mixedprec_wire_version == kMinMixedprecWireVersion &&
                (cfg.mixedprec_compact_metadata || cfg.mixedprec_allow_w10 ||
                 cfg.mixedprec_allow_w12 || cfg.mixedprec_allow_w16)) {
                return StatusCode::Conflict;
            }
            break;
    }

    if (lossy) {
        if (!cfg.pinned) return StatusCode::UnsafeConfig;
        if (cfg.error_budget == 0.0 && !cfg.fallback) return StatusCode::UnsafeConfig;
    }
    return StatusCode::Ok;
}

void overlay_raw(RawKvOptions & dst, const RawKvOptions & src) {
    if (src.codec.has_value()) dst.codec = src.codec;
    if (src.bits.has_value()) dst.bits = src.bits;
    if (src.rank.has_value()) dst.rank = src.rank;
    if (src.block.has_value()) dst.block = src.block;
    if (src.qjl.has_value()) dst.qjl = src.qjl;
    if (src.qjl_projections.has_value()) dst.qjl_projections = src.qjl_projections;
    if (src.error_budget.has_value()) dst.error_budget = src.error_budget;
    if (src.fallback.has_value()) dst.fallback = src.fallback;
    if (src.pinned.has_value()) dst.pinned = src.pinned;
    if (src.salience.has_value()) dst.salience = src.salience;
    if (src.min_compression_ratio.has_value()) dst.min_compression_ratio = src.min_compression_ratio;
    if (src.min_tokens.has_value()) dst.min_tokens = src.min_tokens;
    if (src.min_dim.has_value()) dst.min_dim = src.min_dim;
    if (src.rank_adaptive.has_value()) dst.rank_adaptive = src.rank_adaptive;
    if (src.stack.has_value()) dst.stack = src.stack;
    if (src.mixedprec_wire_version.has_value()) dst.mixedprec_wire_version = src.mixedprec_wire_version;
    if (src.mixedprec_compact_metadata.has_value()) dst.mixedprec_compact_metadata = src.mixedprec_compact_metadata;
    if (src.mixedprec_allow_w10.has_value()) dst.mixedprec_allow_w10 = src.mixedprec_allow_w10;
    if (src.mixedprec_allow_w12.has_value()) dst.mixedprec_allow_w12 = src.mixedprec_allow_w12;
    if (src.mixedprec_allow_w16.has_value()) dst.mixedprec_allow_w16 = src.mixedprec_allow_w16;
    if (src.mixedprec_allocator.has_value()) dst.mixedprec_allocator = src.mixedprec_allocator;
}

StatusCode check_raw_strings(const RawKvOptions & raw) {
    if (raw.codec.has_value()) {
        if (value_looks_secret(*raw.codec)) return StatusCode::SecretDetected;
        if (has_control_chars(*raw.codec)) return StatusCode::MalformedConfig;
    }
    if (raw.stack.has_value()) {
        for (const std::string & s : *raw.stack) {
            if (value_looks_secret(s)) return StatusCode::SecretDetected;
            if (has_control_chars(s)) return StatusCode::MalformedConfig;
        }
    }
    return StatusCode::Ok;
}

StatusCode resolve_merged(const RawKvOptions & raw, ResolvedKvConfig & out) {
    Codec codec = Codec::Ckv2;
    if (raw.codec.has_value()) {
        if (raw.codec->empty()) return StatusCode::InvalidValue;
        if (!parse_codec_name(*raw.codec, codec)) return StatusCode::UnsupportedCodec;
    }

    ResolvedKvConfig cfg = defaults_for(codec);

    if (raw.bits.has_value()) {
        // Explicit zero is only meaningful for KVMP (bits must be 0).
        if (*raw.bits == 0u && codec != Codec::Mixedprec) {
            return StatusCode::OutOfRange;
        }
        cfg.bits = *raw.bits;
    }
    if (raw.rank.has_value()) {
        // KVRE/KVMP require rank 0; explicit zero preserves auto/unused.
        if (*raw.rank == 0u &&
            codec != Codec::Mixedprec && codec != Codec::Rotentropy) {
            return StatusCode::OutOfRange;
        }
        cfg.rank = *raw.rank;
    }
    if (raw.block.has_value()) {
        // KVRE/KVMP allow block=0 (automatic/default).
        if (*raw.block == 0u &&
            codec != Codec::Mixedprec && codec != Codec::Rotentropy) {
            return StatusCode::OutOfRange;
        }
        cfg.block = *raw.block;
    }
    if (raw.error_budget.has_value()) cfg.error_budget = *raw.error_budget;
    if (raw.fallback.has_value()) cfg.fallback = *raw.fallback;
    if (raw.pinned.has_value()) cfg.pinned = *raw.pinned;
    if (raw.salience.has_value()) cfg.salience = *raw.salience;
    if (raw.min_compression_ratio.has_value()) {
        cfg.min_compression_ratio = *raw.min_compression_ratio;
    }
    if (raw.min_tokens.has_value()) cfg.min_tokens = *raw.min_tokens;
    if (raw.min_dim.has_value()) cfg.min_dim = *raw.min_dim;
    if (raw.rank_adaptive.has_value()) cfg.rank_adaptive = *raw.rank_adaptive;
    if (raw.mixedprec_wire_version.has_value()) {
        if (*raw.mixedprec_wire_version < kMinMixedprecWireVersion ||
            *raw.mixedprec_wire_version > kMaxMixedprecWireVersion) {
            return StatusCode::OutOfRange;
        }
        cfg.mixedprec_wire_version =
            static_cast<uint16_t>(*raw.mixedprec_wire_version);
    }
    if (raw.mixedprec_compact_metadata.has_value()) {
        cfg.mixedprec_compact_metadata = *raw.mixedprec_compact_metadata;
    }
    if (raw.mixedprec_allow_w10.has_value()) {
        cfg.mixedprec_allow_w10 = *raw.mixedprec_allow_w10;
    }
    if (raw.mixedprec_allow_w12.has_value()) {
        cfg.mixedprec_allow_w12 = *raw.mixedprec_allow_w12;
    }
    if (raw.mixedprec_allow_w16.has_value()) {
        cfg.mixedprec_allow_w16 = *raw.mixedprec_allow_w16;
    }
    if (raw.mixedprec_allocator.has_value()) {
        if (*raw.mixedprec_allocator > kMaxMixedprecAllocator) {
            return StatusCode::OutOfRange;
        }
        cfg.mixedprec_allocator =
            static_cast<uint8_t>(*raw.mixedprec_allocator);
    }

    const bool qjl_present = raw.qjl.has_value();
    const bool proj_present = raw.qjl_projections.has_value();
    if (qjl_present && !*raw.qjl && proj_present && *raw.qjl_projections > 0u) {
        return StatusCode::Conflict;
    }
    const bool enable_qjl = (qjl_present && *raw.qjl) ||
                            (proj_present && *raw.qjl_projections > 0u);
    const uint32_t projections = proj_present
                                     ? *raw.qjl_projections
                                     : (enable_qjl ? 16u : 0u);
    if (enable_qjl && projections == 0u) return StatusCode::Conflict;
    cfg.use_qjl = enable_qjl;
    cfg.qjl_projections = projections;

    if (raw.stack.has_value()) {
        if (raw.stack->size() > kMaxStackDepth) return StatusCode::OverBudget;
        const StatusCode st = parse_stack_codecs(*raw.stack, cfg.stack);
        if (st != StatusCode::Ok) return st;
    }

    const StatusCode st = validate_resolved_core(cfg);
    if (st != StatusCode::Ok) return st;
    out = cfg;
    return StatusCode::Ok;
}

KvOptionsResult make_reject(StatusCode status,
                            const ResolvedKvConfig & fallback_cfg,
                            const std::vector<std::string> & sources) {
    KvOptionsResult result;
    result.status = status;
    result.reason = status_reason(status);
    result.config = fallback_cfg;
    result.applied_sources = sources;
    result.canonical.clear();
    result.sha256.clear();
    return result;
}

KvOptionsResult resolve_layers(const RawKvOptions * profile,
                               const RawKvOptions * env,
                               const RawKvOptions * request) {
    const ResolvedKvConfig fallback_cfg = defaults_for(Codec::Ckv2);
    std::vector<std::string> sources;
    RawKvOptions merged;

    const RawKvOptions * layers[3] = {profile, env, request};
    const char * names[3] = {"profile", "env", "request"};
    for (int i = 0; i < 3; ++i) {
        if (layers[i] == nullptr) continue;
        const StatusCode sst = check_raw_strings(*layers[i]);
        if (sst != StatusCode::Ok) return make_reject(sst, fallback_cfg, sources);
        if (layers[i]->has_any()) {
            sources.push_back(names[i]);
            overlay_raw(merged, *layers[i]);
        }
    }

    ResolvedKvConfig cfg;
    const StatusCode st = resolve_merged(merged, cfg);
    if (st != StatusCode::Ok) return make_reject(st, fallback_cfg, sources);

    KvOptionsResult result;
    result.status = StatusCode::Ok;
    result.reason = "OK";
    result.config = cfg;
    result.applied_sources = sources;
    result.canonical = canonical_config_text(cfg);
    result.sha256 = sha256_hex(result.canonical);
    return result;
}

} // namespace

// -----------------------------------------------------------------------------
// Public codec helpers
// -----------------------------------------------------------------------------

const char * codec_name(Codec codec) noexcept {
    switch (codec) {
        case Codec::None: return "none";
        case Codec::Lossless: return "lossless";
        case Codec::Ckv2: return "ckv2";
        case Codec::Mps: return "mps";
        case Codec::Kvec: return "kvec";
        case Codec::Kvql: return "kvql";
        case Codec::Astr: return "astr";
        case Codec::Shard: return "shard";
        case Codec::Lattice: return "lattice";
        case Codec::Dictionary: return "dictionary";
        case Codec::Pq: return "pq";
        case Codec::Tt: return "tt";
        case Codec::Autoencoder: return "autoencoder";
        case Codec::Mixed: return "mixed";
        case Codec::Stack: return "stack";
        case Codec::Rotentropy: return "rotentropy";
        case Codec::Mixedprec: return "mixedprec";
    }
    return "unknown";
}

bool parse_codec_name(const std::string & name, Codec & out) noexcept {
    const std::string v = ascii_lower(trim_copy(name));
    if (v == "none" || v == "off" || v == "identity" || v == "raw") {
        out = Codec::None;
        return true;
    }
    if (v == "lossless" || v == "exact") {
        out = Codec::Lossless;
        return true;
    }
    if (v == "ckv2" || v == "ckv2_lossless" || v == "ckv2-lossless") {
        out = Codec::Ckv2;
        return true;
    }
    if (v == "mps" || v == "mps_lowrank" || v == "mps-lowrank" ||
        v == "mps_low_rank") {
        out = Codec::Mps;
        return true;
    }
    if (v == "kvec" || v == "kv_ec" || v == "kvec-error-compensated" ||
        v == "kvec_error_compensated") {
        out = Codec::Kvec;
        return true;
    }
    if (v == "kvql" || v == "kv_quant" || v == "kvql-quant-ladder" ||
        v == "kvql_quant_ladder") {
        out = Codec::Kvql;
        return true;
    }
    if (v == "astr" || v == "astr_kv" || v == "astr-spectral-tensor" ||
        v == "astr_spectral_tensor") {
        out = Codec::Astr;
        return true;
    }
    if (v == "shard" || v == "shard_kv" || v == "shard-kv") {
        out = Codec::Shard;
        return true;
    }
    if (v == "lattice" || v == "lattice_kv" || v == "lattice-kv") {
        out = Codec::Lattice;
        return true;
    }
    if (v == "dictionary" || v == "dict" || v == "dictionary_kv") {
        out = Codec::Dictionary;
        return true;
    }
    if (v == "pq" || v == "product_quant" || v == "product-quant") {
        out = Codec::Pq;
        return true;
    }
    if (v == "tt" || v == "tensor_train" || v == "tensor-train") {
        out = Codec::Tt;
        return true;
    }
    if (v == "autoencoder" || v == "ae" || v == "auto_encoder") {
        out = Codec::Autoencoder;
        return true;
    }
    if (v == "mixed" || v == "mix") {
        out = Codec::Mixed;
        return true;
    }
    if (v == "stack" || v == "pipeline") {
        out = Codec::Stack;
        return true;
    }
    if (v == "rotentropy" || v == "rot_entropy" || v == "rot-entropy" ||
        v == "kvrotentropy" || v == "kv_rotentropy" || v == "kv-rotentropy" ||
        v == "kv_rot_entropy" || v == "kv-rot-entropy" || v == "kvre") {
        out = Codec::Rotentropy;
        return true;
    }
    if (v == "mixedprec" || v == "mixed_prec" || v == "mixed-prec" ||
        v == "mixedprecision" || v == "mixed_precision" ||
        v == "mixed-precision" || v == "kvmp" ||
        v == "kv_mixed_precision" || v == "kv-mixed-precision") {
        out = Codec::Mixedprec;
        return true;
    }
    return false;
}

bool codec_is_lossless(Codec codec) noexcept {
    return codec == Codec::None || codec == Codec::Lossless || codec == Codec::Ckv2;
}

bool codec_is_lossy(Codec codec) noexcept {
    return !codec_is_lossless(codec);
}

bool codec_in_legacy_policy(Codec codec) noexcept {
    switch (codec) {
        case Codec::Ckv2:
        case Codec::Mps:
        case Codec::Kvec:
        case Codec::Kvql:
        case Codec::Astr:
        case Codec::Shard:
        case Codec::Rotentropy:
        case Codec::Mixedprec:
            return true;
        default:
            return false;
    }
}

const char * status_reason(StatusCode status) noexcept {
    switch (status) {
        case StatusCode::Ok: return "OK";
        case StatusCode::InvalidArgument: return "RED:invalid-argument";
        case StatusCode::UnknownOption: return "NODATA:unknown-option";
        case StatusCode::UnsupportedCodec: return "NODATA:unsupported-codec";
        case StatusCode::MissingRequired: return "NODATA:missing-required";
        case StatusCode::MalformedConfig: return "RED:malformed-config";
        case StatusCode::DuplicateOption: return "RED:duplicate-option";
        case StatusCode::InvalidValue: return "RED:invalid-value";
        case StatusCode::NonFinite: return "RED:non-finite";
        case StatusCode::OutOfRange: return "RED:out-of-range";
        case StatusCode::OverBudget: return "RED:over-budget";
        case StatusCode::Conflict: return "RED:conflict";
        case StatusCode::UnsupportedCombination: return "RED:unsupported-combination";
        case StatusCode::UnsafeConfig: return "RED:unsafe-config";
        case StatusCode::SecretDetected: return "RED:secret-detected";
        case StatusCode::EnvInjection: return "RED:env-injection";
        case StatusCode::TamperDetected: return "RED:tamper";
    }
    return "RED:invalid-argument";
}

bool RawKvOptions::has_any() const noexcept {
    return codec.has_value() || bits.has_value() || rank.has_value() ||
           block.has_value() || qjl.has_value() || qjl_projections.has_value() ||
           error_budget.has_value() || fallback.has_value() || pinned.has_value() ||
           salience.has_value() || min_compression_ratio.has_value() ||
           min_tokens.has_value() || min_dim.has_value() ||
           rank_adaptive.has_value() || stack.has_value() ||
           mixedprec_wire_version.has_value() ||
           mixedprec_compact_metadata.has_value() ||
           mixedprec_allow_w10.has_value() ||
           mixedprec_allow_w12.has_value() ||
           mixedprec_allow_w16.has_value() ||
           mixedprec_allocator.has_value();
}

// -----------------------------------------------------------------------------
// Parsers
// -----------------------------------------------------------------------------

ParseResult parse_typed_options(const std::vector<std::string> & tokens) {
    ParseResult result;
    if (tokens.size() > kMaxOptionsPerLayer) {
        result.status = StatusCode::OverBudget;
        result.reason = status_reason(result.status);
        return result;
    }
    for (const std::string & raw_token : tokens) {
        std::string token = trim_copy(raw_token);
        if (token.empty() || has_control_chars(token)) {
            result.status = StatusCode::MalformedConfig;
            result.reason = status_reason(result.status);
            return result;
        }
        if (token.size() >= 2 && token[0] == '-' && token[1] == '-') {
            token = token.substr(2);
        }
        const size_t eq = token.find('=');
        if (eq == std::string::npos) {
            result.status = StatusCode::MalformedConfig;
            result.reason = status_reason(result.status);
            return result;
        }
        const std::string key = trim_copy(token.substr(0, eq));
        const std::string value = token.substr(eq + 1);
        if (key.empty()) {
            result.status = StatusCode::MalformedConfig;
            result.reason = status_reason(result.status);
            return result;
        }
        const StatusCode st = apply_option(result.options, key, value);
        if (st != StatusCode::Ok) {
            result.status = st;
            result.reason = status_reason(st);
            return result;
        }
    }
    result.status = StatusCode::Ok;
    result.reason = "OK";
    return result;
}

ParseResult parse_env_options(
        const std::vector<std::pair<std::string, std::string>> & env) {
    static const char * kPrefix = "CYBER_LLAMA_SERVER_KV_";
    const size_t prefix_len = std::strlen(kPrefix);
    ParseResult result;
    uint32_t relevant = 0;
    for (const auto & kv : env) {
        const std::string & name = kv.first;
        if (name.size() < prefix_len || name.compare(0, prefix_len, kPrefix) != 0) {
            continue;
        }
        if (++relevant > kMaxOptionsPerLayer) {
            result.status = StatusCode::OverBudget;
            result.reason = status_reason(result.status);
            return result;
        }
        if (name.size() == prefix_len) {
            result.status = StatusCode::EnvInjection;
            result.reason = status_reason(result.status);
            return result;
        }
        const std::string suffix = name.substr(prefix_len);
        for (unsigned char c : suffix) {
            if (!(std::isalnum(c) || c == '_')) {
                result.status = StatusCode::EnvInjection;
                result.reason = status_reason(result.status);
                return result;
            }
        }
        const std::string upper_suffix = ascii_upper(suffix);
        const std::string key = env_suffix_to_key(upper_suffix);
        if (key == "?secret") {
            result.status = StatusCode::SecretDetected;
            result.reason = status_reason(result.status);
            return result;
        }
        if (key == "?unknown") {
            result.status = StatusCode::UnknownOption;
            result.reason = status_reason(result.status);
            return result;
        }
        std::string value = trim_copy(kv.second);
        if (value_looks_secret(value)) {
            result.status = StatusCode::SecretDetected;
            result.reason = status_reason(result.status);
            return result;
        }
        if (kv.second.size() > kMaxOptionValueBytes) {
            result.status = StatusCode::OverBudget;
            result.reason = status_reason(result.status);
            return result;
        }
        if (!env_value_is_safe(value)) {
            result.status = StatusCode::EnvInjection;
            result.reason = status_reason(result.status);
            return result;
        }
        const StatusCode st = apply_option(result.options, key, value);
        if (st != StatusCode::Ok) {
            result.status = st;
            result.reason = status_reason(st);
            return result;
        }
    }
    result.status = StatusCode::Ok;
    result.reason = "OK";
    return result;
}

ParseResult parse_envp(const char * const * envp) {
    std::vector<std::pair<std::string, std::string>> env;
    if (envp != nullptr) {
        static const char * kPrefix = "CYBER_LLAMA_SERVER_KV_";
        const size_t prefix_len = std::strlen(kPrefix);
        for (size_t i = 0; envp[i] != nullptr; ++i) {
            const char * entry = envp[i];
            if (entry == nullptr) continue;
            const char * eq = std::strchr(entry, '=');
            const size_t name_len = eq != nullptr
                                        ? static_cast<size_t>(eq - entry)
                                        : std::strlen(entry);
            if (name_len < prefix_len || std::strncmp(entry, kPrefix, prefix_len) != 0) {
                continue;
            }
            const std::string name(entry, name_len);
            const std::string value = eq != nullptr ? std::string(eq + 1) : std::string();
            if (eq == nullptr) {
                ParseResult result;
                result.status = StatusCode::EnvInjection;
                result.reason = status_reason(result.status);
                return result;
            }
            env.emplace_back(name, value);
            if (env.size() > kMaxOptionsPerLayer) {
                ParseResult result;
                result.status = StatusCode::OverBudget;
                result.reason = status_reason(result.status);
                return result;
            }
        }
    }
    return parse_env_options(env);
}

ParseResult parse_structured_config(const std::string & text) {
    ParseResult result;
    if (text.size() > kMaxConfigTextBytes) {
        result.status = StatusCode::OverBudget;
        result.reason = status_reason(result.status);
        return result;
    }
    for (unsigned char c : text) {
        if (c == 0u || (c < 0x20u && c != '\n' && c != '\r' && c != '\t')) {
            result.status = StatusCode::MalformedConfig;
            result.reason = status_reason(result.status);
            return result;
        }
    }
    const std::string trimmed = trim_copy(text);
    if (trimmed.empty()) {
        result.status = StatusCode::Ok;
        result.reason = "OK";
        return result;
    }
    if (trimmed.front() == '{') {
        return parse_flat_json(trimmed);
    }
    size_t pos = 0;
    uint32_t count = 0;
    while (pos <= text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        pos = nl + 1;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim_copy(line);
        if (line.empty()) {
            if (nl == text.size()) break;
            continue;
        }
        size_t sep = line.find('=');
        const size_t colon = line.find(':');
        if (sep == std::string::npos || (colon != std::string::npos && colon < sep)) {
            sep = colon;
        }
        if (sep == std::string::npos) {
            result.status = StatusCode::MalformedConfig;
            result.reason = status_reason(result.status);
            return result;
        }
        const std::string key = trim_copy(line.substr(0, sep));
        const std::string value = trim_copy(line.substr(sep + 1));
        if (key.empty()) {
            result.status = StatusCode::MalformedConfig;
            result.reason = status_reason(result.status);
            return result;
        }
        if (++count > kMaxOptionsPerLayer) {
            result.status = StatusCode::OverBudget;
            result.reason = status_reason(result.status);
            return result;
        }
        const StatusCode st = apply_option(result.options, key, value);
        if (st != StatusCode::Ok) {
            result.status = st;
            result.reason = status_reason(st);
            return result;
        }
        if (nl == text.size()) break;
    }
    result.status = StatusCode::Ok;
    result.reason = "OK";
    return result;
}

// -----------------------------------------------------------------------------
// Resolution / controls / descriptor
// -----------------------------------------------------------------------------

KvOptionsResult resolve_kv_options(const RawKvOptions * profile,
                                   const RawKvOptions * env,
                                   const RawKvOptions * request) {
    return resolve_layers(profile, env, request);
}

KvOptionsResult parse_and_resolve(
        const std::string & structured_profile,
        const std::vector<std::pair<std::string, std::string>> & env,
        const std::vector<std::string> & request_options) {
    const ResolvedKvConfig fallback_cfg = defaults_for(Codec::Ckv2);
    std::vector<std::string> sources;

    const ParseResult profile = parse_structured_config(structured_profile);
    if (!profile.ok()) return make_reject(profile.status, fallback_cfg, sources);
    if (profile.options.has_any()) sources.push_back("profile");

    const ParseResult env_parsed = parse_env_options(env);
    if (!env_parsed.ok()) return make_reject(env_parsed.status, fallback_cfg, sources);
    if (env_parsed.options.has_any()) sources.push_back("env");

    const ParseResult request = parse_typed_options(request_options);
    if (!request.ok()) return make_reject(request.status, fallback_cfg, sources);
    if (request.options.has_any()) sources.push_back("request");

    return resolve_layers(&profile.options, &env_parsed.options, &request.options);
}

KvOptionsResult parse_and_resolve_envp(
        const std::string & structured_profile,
        const char * const * envp,
        const std::vector<std::string> & request_options) {
    const ResolvedKvConfig fallback_cfg = defaults_for(Codec::Ckv2);
    std::vector<std::string> sources;

    const ParseResult profile = parse_structured_config(structured_profile);
    if (!profile.ok()) return make_reject(profile.status, fallback_cfg, sources);
    if (profile.options.has_any()) sources.push_back("profile");

    const ParseResult env_parsed = parse_envp(envp);
    if (!env_parsed.ok()) return make_reject(env_parsed.status, fallback_cfg, sources);
    if (env_parsed.options.has_any()) sources.push_back("env");

    const ParseResult request = parse_typed_options(request_options);
    if (!request.ok()) return make_reject(request.status, fallback_cfg, sources);
    if (request.options.has_any()) sources.push_back("request");

    return resolve_layers(&profile.options, &env_parsed.options, &request.options);
}

// -----------------------------------------------------------------------------
// Canonical text / receipts / validation
// -----------------------------------------------------------------------------

std::string canonical_config_text(const ResolvedKvConfig & cfg) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "schema=server_kv_options_v" << kSchemaVersion << "\n";
    os << "codec=" << codec_name(cfg.codec) << "\n";
    os << "bits=" << cfg.bits << "\n";
    os << "rank=" << cfg.rank << "\n";
    os << "block=" << cfg.block << "\n";
    os << "qjl=" << (cfg.use_qjl ? "true" : "false") << "\n";
    os << "qjl_projections=" << cfg.qjl_projections << "\n";
    os << "error_budget=" << format_double(cfg.error_budget) << "\n";
    os << "fallback=" << (cfg.fallback ? "true" : "false") << "\n";
    os << "pinned=" << (cfg.pinned ? "true" : "false") << "\n";
    os << "salience=" << join_salience(cfg.salience) << "\n";
    os << "min_compression_ratio=" << format_double(cfg.min_compression_ratio) << "\n";
    os << "min_tokens=" << cfg.min_tokens << "\n";
    os << "min_dim=" << cfg.min_dim << "\n";
    os << "rank_adaptive=" << (cfg.rank_adaptive ? "true" : "false") << "\n";
    // KVMP v2 fields are emitted only when non-default so every pre-R372
    // config keeps its exact canonical text and SHA-256 digest.
    if (cfg.mixedprec_wire_version != kMinMixedprecWireVersion) {
        os << "mixedprec_wire_version=" << cfg.mixedprec_wire_version << "\n";
    }
    if (cfg.mixedprec_compact_metadata) {
        os << "mixedprec_compact_metadata=true\n";
    }
    if (cfg.mixedprec_allow_w10) os << "mixedprec_allow_w10=true\n";
    if (cfg.mixedprec_allow_w12) os << "mixedprec_allow_w12=true\n";
    if (cfg.mixedprec_allow_w16) os << "mixedprec_allow_w16=true\n";
    if (cfg.mixedprec_allocator != 0u) {
        os << "mixedprec_allocator="
           << static_cast<unsigned>(cfg.mixedprec_allocator) << "\n";
    }
    os << "stack=" << join_codecs(cfg.stack);
    return os.str();
}

std::string sha256_hex(const void * data, size_t len) {
    Sha256 ctx;
    if (data != nullptr && len != 0) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[32];
    ctx.final(digest);
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 32; ++i) {
        out.push_back(hex[(digest[i] >> 4) & 0x0fu]);
        out.push_back(hex[digest[i] & 0x0fu]);
    }
    return out;
}

std::string sha256_hex(const std::string & bytes) {
    return sha256_hex(bytes.data(), bytes.size());
}

std::string config_sha256(const ResolvedKvConfig & config) {
    return sha256_hex(canonical_config_text(config));
}

bool verify_kv_options_receipt(const KvOptionsResult & result, std::string * reason) {
    if (!result.ok()) {
        if (reason != nullptr) *reason = result.reason;
        return false;
    }
    if (result.reason != "OK") {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    const std::string canonical = canonical_config_text(result.config);
    if (canonical != result.canonical) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    const std::string digest = sha256_hex(canonical);
    if (digest != result.sha256) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

StatusCode validate_resolved_kv_config(const ResolvedKvConfig & config,
                                       std::string * detail) {
    const StatusCode st = validate_resolved_core(config);
    if (detail != nullptr) *detail = status_reason(st);
    return st;
}

LegacyKvPolicyDescriptor to_legacy_policy_descriptor(const ResolvedKvConfig & cfg) {
    LegacyKvPolicyDescriptor d;
    if (!codec_in_legacy_policy(cfg.codec)) {
        d.supported = false;
        return d;
    }
    d.supported = true;
    d.min_compression_ratio = cfg.min_compression_ratio;
    d.min_tokens = cfg.min_tokens;
    d.min_dim = cfg.min_dim;

    switch (cfg.codec) {
        case Codec::Ckv2:
            d.codec = "ckv2-lossless";
            d.max_relative_error = 0.05;
            d.fallback_to_ckv2 = false;
            break;
        case Codec::Mps:
            d.codec = "mps-lowrank";
            d.max_relative_error = cfg.error_budget;
            d.fallback_to_ckv2 = cfg.fallback;
            d.mps_max_rank = cfg.rank;
            d.mps_max_rel_error = cfg.error_budget;
            d.mps_lossless_fallback = cfg.fallback;
            d.rank_adaptive = cfg.rank_adaptive;
            d.rank_policy_min_rank = 1;
            d.rank_policy_max_rank = cfg.rank_adaptive ? cfg.rank : 32u;
            d.rank_policy_max_rel_error = cfg.error_budget;
            d.rank_policy_max_rank_ratio = 0.5;
            break;
        case Codec::Kvec:
            d.codec = "kvec-error-compensated";
            d.max_relative_error = cfg.error_budget;
            d.fallback_to_ckv2 = cfg.fallback;
            d.kvec_block_size = cfg.block;
            d.kvec_bits = static_cast<uint8_t>(cfg.bits);
            break;
        case Codec::Kvql:
            d.codec = "kvql-quant-ladder";
            d.max_relative_error = cfg.error_budget;
            d.fallback_to_ckv2 = cfg.fallback;
            d.kvquant_block_size = cfg.block;
            d.kvquant_bits = static_cast<uint8_t>(cfg.bits);
            d.kvquant_rotate = true;
            break;
        case Codec::Astr: {
            d.codec = "astr-spectral-tensor";
            d.max_relative_error = cfg.error_budget;
            d.fallback_to_ckv2 = cfg.fallback;
            d.salience = cfg.salience;
            d.astr_max_rank = cfg.rank;
            d.astr_max_rel_error = cfg.error_budget;
            d.astr_lossless_fallback = cfg.fallback;
            if (cfg.block != 0u) {
                d.astr_block_sizes = {cfg.block};
            } else {
                d.astr_block_sizes = {8u, 16u, 32u, 64u};
            }
            std::vector<uint8_t> ladder;
            for (uint8_t candidate : {0u, 2u, 4u, 6u, 8u}) {
                if (candidate <= cfg.bits) ladder.push_back(candidate);
            }
            if (std::find(ladder.begin(), ladder.end(),
                          static_cast<uint8_t>(cfg.bits)) == ladder.end()) {
                ladder.push_back(static_cast<uint8_t>(cfg.bits));
                std::sort(ladder.begin(), ladder.end());
            }
            d.astr_bit_ladder = ladder;
            break;
        }
        case Codec::Shard:
            d.codec = "shard-kv";
            d.max_relative_error = cfg.error_budget;
            d.fallback_to_ckv2 = cfg.fallback;
            d.salience = cfg.salience;
            d.shard_max_rank = cfg.rank;
            d.shard_group_size = cfg.block;
            d.shard_target_residual_bits = static_cast<double>(cfg.bits);
            d.shard_use_qjl = cfg.use_qjl;
            d.shard_qjl_projections = cfg.qjl_projections;
            d.shard_allow_lossless_fallback = cfg.fallback;
            d.shard_max_rel_error = cfg.error_budget;
            break;
        case Codec::Rotentropy:
            d.codec = "kv-rot-entropy";
            d.max_relative_error = cfg.error_budget;
            d.fallback_to_ckv2 = cfg.fallback;
            d.kvrot.block_size = cfg.block != 0u ? cfg.block : 32u;
            d.kvrot.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
            d.kvrot.bit_mode = kvrotent::KvRotBitMode::Fixed;
            d.kvrot.bits = static_cast<uint8_t>(cfg.bits);
            d.kvrot.min_bits = 2u;
            d.kvrot.max_bits = 8u;
            d.kvrot.target_rel_error = cfg.error_budget;
            d.kvrot.rotate = true;
            d.kvrot.scale_format = kvrotent::KvRotScaleFormat::Auto;
            d.kvrot.allow_entropy = true;
            d.kvrot.allow_outlier_split = true;
            d.kvrot.allow_raw_fallback = cfg.fallback;
            d.kvrot.lossless_raw = false;
            break;
        case Codec::Mixedprec:
            d.codec = "kv-mixed-precision";
            d.max_relative_error = cfg.error_budget;
            d.fallback_to_ckv2 = cfg.fallback;
            d.kvmp.tile_size = cfg.block != 0u ? cfg.block : 64u;
            d.kvmp.row_width = 0u;
            d.kvmp.rotate = true;
            d.kvmp.allow_entropy = true;
            d.kvmp.allow_raw_tiles = true;
            d.kvmp.allow_raw_fallback = cfg.fallback;
            d.kvmp.max_rel_error = cfg.error_budget;
            d.kvmp.max_tile_rel_error = 0.0;
            d.kvmp.max_abs_error = 0.0;
            d.kvmp.wire_version = cfg.mixedprec_wire_version;
            d.kvmp.compact_metadata = cfg.mixedprec_compact_metadata;
            d.kvmp.allow_w10 = cfg.mixedprec_allow_w10;
            d.kvmp.allow_w12 = cfg.mixedprec_allow_w12;
            d.kvmp.allow_w16 = cfg.mixedprec_allow_w16;
            d.kvmp.allocator = cfg.mixedprec_allocator;
            break;
        default:
            d.supported = false;
            break;
    }
    return d;
}

ResolvedKvConfig default_kv_config() {
    return defaults_for(Codec::Ckv2);
}

ResolvedKvConfig no_compression_kv_config() {
    ResolvedKvConfig cfg = defaults_for(Codec::None);
    cfg.min_compression_ratio = 1.0;
    return cfg;
}

MatchedKvControls make_matched_kv_controls() {
    MatchedKvControls controls;
    controls.default_arm = default_kv_config();
    controls.no_compression_arm = no_compression_kv_config();
    // Keep matched non-codec knobs identical across arms.
    controls.no_compression_arm.min_tokens = controls.default_arm.min_tokens;
    controls.no_compression_arm.min_dim = controls.default_arm.min_dim;
    controls.no_compression_arm.pinned = controls.default_arm.pinned;
    controls.no_compression_arm.salience = controls.default_arm.salience;
    return controls;
}

} // namespace serverkv
} // namespace cyber_llama
