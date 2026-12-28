#include "cyber_llama/experience_store.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <utility>

namespace cyber_llama {
namespace experience {

namespace {

// -----------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4)
// -----------------------------------------------------------------------------

inline std::uint32_t rotr32(std::uint32_t x, std::uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

std::string sha256_raw_hex(std::string_view data) {
    static const std::uint32_t k[64] = {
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
    std::uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    std::string msg(data);
    const std::uint64_t bit_len = static_cast<std::uint64_t>(msg.size()) * 8u;
    msg.push_back(static_cast<char>(0x80));
    while ((msg.size() % 64u) != 56u) {
        msg.push_back(static_cast<char>(0x00));
    }
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<char>((bit_len >> (i * 8)) & 0xffu));
    }

    for (std::size_t off = 0; off < msg.size(); off += 64u) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const unsigned char * p =
                reinterpret_cast<const unsigned char *>(msg.data() + off + i * 4);
            w[i] = (static_cast<std::uint32_t>(p[0]) << 24) |
                   (static_cast<std::uint32_t>(p[1]) << 16) |
                   (static_cast<std::uint32_t>(p[2]) << 8) |
                   static_cast<std::uint32_t>(p[3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const std::uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(hex[(h[i] >> shift) & 0xfu]);
        }
    }
    return out;
}

bool is_hex64(std::string_view value) noexcept {
    if (value.size() != 64) return false;
    for (char c : value) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                        (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    return true;
}

std::string lower_sha(std::string_view value) {
    std::string out(value);
    for (char & c : out) {
        if (c >= 'A' && c <= 'F') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool normalize_sha(std::string & value) noexcept {
    if (!is_hex64(value)) return false;
    value = lower_sha(value);
    return true;
}

std::string genesis_hash() { return std::string(64, '0'); }

// -----------------------------------------------------------------------------
// Minimal strict canonical JSON DOM (non-negative integers only)
// -----------------------------------------------------------------------------

struct JVal {
    enum class Type { Null, Bool, UInt, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    std::uint64_t u = 0;
    std::string s;
    std::vector<JVal> a;
    std::vector<std::pair<std::string, JVal>> o;

    static JVal make_bool(bool v) {
        JVal j; j.type = Type::Bool; j.b = v; return j;
    }
    static JVal make_uint(std::uint64_t v) {
        JVal j; j.type = Type::UInt; j.u = v; return j;
    }
    static JVal make_str(std::string v) {
        JVal j; j.type = Type::String; j.s = std::move(v); return j;
    }
    static JVal make_array() {
        JVal j; j.type = Type::Array; return j;
    }
    static JVal make_object() {
        JVal j; j.type = Type::Object; return j;
    }
    void set(const std::string & key, JVal value) {
        for (auto & kv : o) {
            if (kv.first == key) { kv.second = std::move(value); return; }
        }
        o.emplace_back(key, std::move(value));
    }
};

void json_escape(const std::string & in, std::string & out) {
    static const char * hex = "0123456789abcdef";
    out.push_back('"');
    for (unsigned char c : in) {
        if (c == '"') {
            out += "\\\"";
        } else if (c == '\\') {
            out += "\\\\";
        } else if (c < 0x20u) {
            out += "\\u00";
            out.push_back(hex[(c >> 4) & 0xfu]);
            out.push_back(hex[c & 0xfu]);
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
}

void json_encode_into(const JVal & v, std::string & out) {
    switch (v.type) {
        case JVal::Type::Null:
            out += "null";
            break;
        case JVal::Type::Bool:
            out += v.b ? "true" : "false";
            break;
        case JVal::Type::UInt:
            out += std::to_string(v.u);
            break;
        case JVal::Type::String:
            json_escape(v.s, out);
            break;
        case JVal::Type::Array: {
            out.push_back('[');
            for (std::size_t i = 0; i < v.a.size(); ++i) {
                if (i != 0) out.push_back(',');
                json_encode_into(v.a[i], out);
            }
            out.push_back(']');
            break;
        }
        case JVal::Type::Object: {
            std::vector<std::size_t> order(v.o.size());
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
                return v.o[x].first < v.o[y].first;
            });
            out.push_back('{');
            for (std::size_t i = 0; i < order.size(); ++i) {
                if (i != 0) out.push_back(',');
                json_escape(v.o[order[i]].first, out);
                out.push_back(':');
                json_encode_into(v.o[order[i]].second, out);
            }
            out.push_back('}');
            break;
        }
    }
}

std::string json_encode(const JVal & v) {
    std::string out;
    json_encode_into(v, out);
    return out;
}

class JsonParser {
public:
    explicit JsonParser(const std::string & s) : s_(s) {}

    bool parse(JVal & out) {
        if (!parse_value(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { ++pos_; }
            else break;
        }
    }

    bool parse_value(JVal & out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '"') {
            std::string str;
            if (!parse_string(str)) return false;
            out = JVal::make_str(std::move(str));
            return true;
        }
        if (c == '{') return parse_object(out);
        if (c == '[') return parse_array(out);
        if (c == 't') return literal("true", JVal::make_bool(true), out);
        if (c == 'f') return literal("false", JVal::make_bool(false), out);
        if (c == 'n') return literal("null", JVal(), out);
        if (c >= '0' && c <= '9') return parse_uint(out);
        return false;
    }

    bool literal(const char * text, JVal val, JVal & out) {
        const std::size_t n = std::strlen(text);
        if (s_.compare(pos_, n, text) != 0) return false;
        pos_ += n;
        out = std::move(val);
        return true;
    }

    bool parse_uint(JVal & out) {
        const std::size_t start = pos_;
        std::uint64_t v = 0;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            const std::uint64_t d = static_cast<std::uint64_t>(s_[pos_] - '0');
            if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10u) return false;
            v = v * 10u + d;
            ++pos_;
        }
        if (pos_ == start) return false;
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            return false;
        }
        out = JVal::make_uint(v);
        return true;
    }

    bool parse_string(std::string & out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char e = s_[pos_++];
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
                        if (pos_ + 4 > s_.size()) return false;
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDFFFu) return false;
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        return false;
                }
            } else if (c < 0x20u) {
                return false;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return false;
    }

    bool parse_array(JVal & out) {
        if (s_[pos_] != '[') return false;
        ++pos_;
        out = JVal::make_array();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        while (true) {
            JVal item;
            if (!parse_value(item)) return false;
            out.a.push_back(std::move(item));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ',') { ++pos_; continue; }
            if (s_[pos_] == ']') { ++pos_; return true; }
            return false;
        }
    }

    bool parse_object(JVal & out) {
        if (s_[pos_] != '{') return false;
        ++pos_;
        out = JVal::make_object();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        while (true) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') return false;
            std::string key;
            if (!parse_string(key)) return false;
            for (const auto & kv : out.o) {
                if (kv.first == key) return false;
            }
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            JVal value;
            if (!parse_value(value)) return false;
            out.o.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ',') { ++pos_; continue; }
            if (s_[pos_] == '}') { ++pos_; return true; }
            return false;
        }
    }

    const std::string & s_;
    std::size_t pos_ = 0;
};

bool jget(const JVal & obj, const char * key, const JVal *& out) {
    if (obj.type != JVal::Type::Object) return false;
    for (const auto & kv : obj.o) {
        if (kv.first == key) { out = &kv.second; return true; }
    }
    return false;
}
bool jget_str(const JVal & obj, const char * key, std::string & out) {
    const JVal * v = nullptr;
    if (!jget(obj, key, v) || v->type != JVal::Type::String) return false;
    out = v->s;
    return true;
}
bool jget_uint(const JVal & obj, const char * key, std::uint64_t & out) {
    const JVal * v = nullptr;
    if (!jget(obj, key, v) || v->type != JVal::Type::UInt) return false;
    out = v->u;
    return true;
}
bool jget_bool(const JVal & obj, const char * key, bool & out) {
    const JVal * v = nullptr;
    if (!jget(obj, key, v) || v->type != JVal::Type::Bool) return false;
    out = v->b;
    return true;
}
bool jget_array(const JVal & obj, const char * key, const JVal *& out) {
    const JVal * v = nullptr;
    if (!jget(obj, key, v) || v->type != JVal::Type::Array) return false;
    out = v;
    return true;
}
bool jget_obj(const JVal & obj, const char * key, const JVal *& out) {
    const JVal * v = nullptr;
    if (!jget(obj, key, v) || v->type != JVal::Type::Object) return false;
    out = v;
    return true;
}

// -----------------------------------------------------------------------------
// Enum name / parse helpers
// -----------------------------------------------------------------------------

bool outcome_status_from_name(const std::string & s, OutcomeStatus & out) {
    if (s == "NODATA:missing-outcome") { out = OutcomeStatus::Missing; return true; }
    if (s == "unverified") { out = OutcomeStatus::Unverified; return true; }
    if (s == "verified-success") { out = OutcomeStatus::VerifiedSuccess; return true; }
    if (s == "verified-failure") { out = OutcomeStatus::VerifiedFailure; return true; }
    return false;
}

bool failure_class_from_name(const std::string & s, FailureClass & out) {
    for (int i = 0; i <= static_cast<int>(FailureClass::Unknown); ++i) {
        const FailureClass c = static_cast<FailureClass>(i);
        if (s == failure_class_name(c)) { out = c; return true; }
    }
    return false;
}

bool evidence_kind_from_name(const std::string & s, EvidenceKind & out) {
    for (int i = 0; i <= static_cast<int>(EvidenceKind::Other); ++i) {
        const EvidenceKind k = static_cast<EvidenceKind>(i);
        if (s == evidence_kind_name(k)) { out = k; return true; }
    }
    return false;
}

bool split_from_name(const std::string & s, Split & out) {
    for (int i = 0; i <= static_cast<int>(Split::Unknown); ++i) {
        const Split v = static_cast<Split>(i);
        if (s == split_name(v)) { out = v; return true; }
    }
    return false;
}

bool role_from_name(const std::string & s, Role & out) {
    if (s == "normal") { out = Role::Normal; return true; }
    if (s == "control") { out = Role::Control; return true; }
    return false;
}

bool rights_basis_from_name(const std::string & s, RightsBasis & out) {
    for (int i = 0; i <= static_cast<int>(RightsBasis::Quarantined); ++i) {
        const RightsBasis b = static_cast<RightsBasis>(i);
        if (s == rights_basis_name(b)) { out = b; return true; }
    }
    return false;
}

bool outcome_status_known(OutcomeStatus s) noexcept {
    const int v = static_cast<int>(s);
    return v >= 0 && v <= static_cast<int>(OutcomeStatus::VerifiedFailure);
}
bool failure_class_known(FailureClass c) noexcept {
    const int v = static_cast<int>(c);
    return v >= 0 && v <= static_cast<int>(FailureClass::Unknown);
}
bool evidence_kind_known(EvidenceKind k) noexcept {
    const int v = static_cast<int>(k);
    return v >= 0 && v <= static_cast<int>(EvidenceKind::Other);
}

// -----------------------------------------------------------------------------
// Secret scanner (deterministic patterns; never persists matched bytes)
// -----------------------------------------------------------------------------

bool is_alnum_hex(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
struct Match {
    std::size_t start = 0;
    std::size_t length = 0;
    const char * kind = "";
};

void add_prefixed_match(std::vector<Match> & matches, const std::string & in,
                        const char * prefix, std::size_t min_tail,
                        const char * kind) {
    const std::size_t plen = std::strlen(prefix);
    std::size_t pos = 0;
    while (pos + plen <= in.size()) {
        const std::size_t found = in.find(prefix, pos);
        if (found == std::string::npos) break;
        std::size_t end = found + plen;
        while (end < in.size() && (is_alnum_hex(in[end]) || in[end] == '_' || in[end] == '-' || in[end] == '.')) {
            ++end;
        }
        if (end - (found + plen) >= min_tail) {
            matches.push_back(Match{found, end - found, kind});
        }
        pos = end > found ? end : found + 1;
    }
}

std::vector<Match> scan_secrets(const std::string & in) {
    std::vector<Match> matches;
    add_prefixed_match(matches, in, "sk-", 16, "api-key-sk");
    add_prefixed_match(matches, in, "AKIA", 16, "aws-access-key");
    add_prefixed_match(matches, in, "ghp_", 20, "github-token");
    add_prefixed_match(matches, in, "github_pat_", 20, "github-token");
    add_prefixed_match(matches, in, "xoxb-", 12, "slack-token");
    add_prefixed_match(matches, in, "AIza", 20, "google-api-key");
    add_prefixed_match(matches, in, "Bearer ", 8, "bearer-token");
    add_prefixed_match(matches, in, "password=", 1, "password-assignment");
    add_prefixed_match(matches, in, "token=", 4, "token-assignment");
    add_prefixed_match(matches, in, "secret=", 4, "secret-assignment");

    const std::string pem_begin = "-----BEGIN ";
    std::size_t pos = 0;
    while (true) {
        const std::size_t b = in.find(pem_begin, pos);
        if (b == std::string::npos) break;
        const std::size_t key = in.find("PRIVATE KEY-----", b);
        if (key == std::string::npos) break;
        const std::size_t label_end = key + std::strlen("PRIVATE KEY-----");
        std::size_t end = in.find("-----END ", label_end);
        if (end == std::string::npos) end = in.size();
        matches.push_back(Match{b, end - b, "pem-private-key"});
        pos = end > b ? end : b + 1;
    }

    std::sort(matches.begin(), matches.end(), [](const Match & a, const Match & b) {
        if (a.start != b.start) return a.start < b.start;
        return a.length > b.length;
    });
    std::vector<Match> merged;
    for (const Match & m : matches) {
        if (!merged.empty() && m.start < merged.back().start + merged.back().length) {
            const std::size_t end1 = merged.back().start + merged.back().length;
            const std::size_t end2 = m.start + m.length;
            if (end2 > end1) merged.back().length = end2 - merged.back().start;
            continue;
        }
        merged.push_back(m);
    }
    return merged;
}

// -----------------------------------------------------------------------------
// Record canonical JSON build / decode
// -----------------------------------------------------------------------------

JVal rights_to_json(const RightsFlags & r) {
    JVal o = JVal::make_object();
    o.set("basis", JVal::make_str(rights_basis_name(r.basis)));
    o.set("owner_authorized", JVal::make_bool(r.owner_authorized));
    o.set("exportable", JVal::make_bool(r.exportable));
    o.set("quarantined", JVal::make_bool(r.quarantined));
    o.set("quarantine_reason", JVal::make_str(r.quarantine_reason));
    return o;
}

JVal privacy_to_json(const PrivacyFlags & p) {
    JVal o = JVal::make_object();
    o.set("contains_personal_data", JVal::make_bool(p.contains_personal_data));
    o.set("contains_secret_material", JVal::make_bool(p.contains_secret_material));
    o.set("synthetic_only", JVal::make_bool(p.synthetic_only));
    return o;
}

JVal evidence_to_json(const EvidenceRef & e) {
    JVal o = JVal::make_object();
    o.set("id", JVal::make_str(e.id));
    o.set("kind", JVal::make_str(evidence_kind_name(e.kind)));
    o.set("content_sha256", JVal::make_str(e.content_sha256));
    o.set("source_ref", JVal::make_str(e.source_ref));
    o.set("verified", JVal::make_bool(e.verified));
    return o;
}

std::string evidence_status_string(const std::vector<EvidenceRef> & refs) {
    if (refs.empty()) return "NODATA:missing-evidence";
    bool all_verified = true;
    for (const auto & r : refs) {
        if (!r.verified) all_verified = false;
    }
    return all_verified ? "verified" : "NODATA:unverified-evidence";
}

JVal record_to_json(const StoredRecord & r) {
    JVal o = JVal::make_object();
    o.set("schema", JVal::make_uint(kExperienceStoreSchema));
    o.set("request_hash", JVal::make_str(r.request_hash));
    o.set("response_hash", JVal::make_str(r.response_hash));
    o.set("task_id", JVal::make_str(r.task_id));
    o.set("producer_id", JVal::make_str(r.producer_id));
    o.set("judge_id", JVal::make_str(r.judge_id));
    o.set("outcome_status", JVal::make_str(outcome_status_name(r.outcome_status)));
    o.set("failure_class", JVal::make_str(failure_class_name(r.failure_class)));
    o.set("verifier_verified", JVal::make_bool(r.verifier_verified));
    o.set("verifier_ref", JVal::make_str(r.verifier_ref));
    o.set("evidence_status", JVal::make_str(evidence_status_string(r.evidence)));
    o.set("timestamp", JVal::make_uint(r.timestamp));
    o.set("epoch", JVal::make_uint(r.epoch));
    o.set("split", JVal::make_str(split_name(r.split)));
    o.set("role", JVal::make_str(role_name(r.role)));
    o.set("rights", rights_to_json(r.rights));
    o.set("privacy", privacy_to_json(r.privacy));
    o.set("failure_detail_ref", JVal::make_str(r.failure_detail_ref));
    o.set("redaction_count", JVal::make_uint(r.redaction_count));

    JVal ev = JVal::make_array();
    for (const auto & e : r.evidence) ev.a.push_back(evidence_to_json(e));
    o.set("evidence", std::move(ev));

    JVal cit = JVal::make_array();
    for (const auto & e : r.citations) cit.a.push_back(evidence_to_json(e));
    o.set("citations", std::move(cit));

    JVal red = JVal::make_array();
    for (const auto & h : r.redaction_hashes) red.a.push_back(JVal::make_str(h));
    o.set("redaction_hashes", std::move(red));
    return o;
}

bool decode_evidence_array(const JVal & arr, std::vector<EvidenceRef> & out) {
    if (arr.type != JVal::Type::Array) return false;
    out.clear();
    for (const auto & item : arr.a) {
        if (item.type != JVal::Type::Object) return false;
        EvidenceRef e;
        std::string kind_name;
        if (!jget_str(item, "id", e.id)) return false;
        if (!jget_str(item, "kind", kind_name)) return false;
        if (!evidence_kind_from_name(kind_name, e.kind)) return false;
        if (!jget_str(item, "content_sha256", e.content_sha256)) return false;
        if (!normalize_sha(e.content_sha256)) return false;
        if (!jget_str(item, "source_ref", e.source_ref)) return false;
        if (!jget_bool(item, "verified", e.verified)) return false;
        out.push_back(std::move(e));
    }
    return true;
}

bool decode_record(const JVal & obj, StoredRecord & r, std::string & why) {
    if (obj.type != JVal::Type::Object) { why = "record-not-object"; return false; }
    std::uint64_t schema = 0;
    if (!jget_uint(obj, "schema", schema) || schema != kExperienceStoreSchema) {
        why = "record-schema"; return false;
    }
    if (!jget_str(obj, "request_hash", r.request_hash)) { why = "request_hash"; return false; }
    if (!jget_str(obj, "response_hash", r.response_hash)) { why = "response_hash"; return false; }
    if (!normalize_sha(r.request_hash) || !normalize_sha(r.response_hash)) {
        why = "record-sha"; return false;
    }
    if (!jget_str(obj, "task_id", r.task_id)) { why = "task_id"; return false; }
    if (!jget_str(obj, "producer_id", r.producer_id)) { why = "producer_id"; return false; }
    if (!jget_str(obj, "judge_id", r.judge_id)) { why = "judge_id"; return false; }

    std::string os;
    if (!jget_str(obj, "outcome_status", os) || !outcome_status_from_name(os, r.outcome_status)) {
        why = "outcome_status"; return false;
    }
    std::string fc;
    if (!jget_str(obj, "failure_class", fc) || !failure_class_from_name(fc, r.failure_class)) {
        why = "failure_class"; return false;
    }
    if (!jget_bool(obj, "verifier_verified", r.verifier_verified)) { why = "verifier_verified"; return false; }
    if (!jget_str(obj, "verifier_ref", r.verifier_ref)) { why = "verifier_ref"; return false; }
    std::string es;
    if (!jget_str(obj, "evidence_status", es)) { why = "evidence_status"; return false; }
    if (es != "verified" && es != "NODATA:missing-evidence" && es != "NODATA:unverified-evidence") {
        why = "evidence_status-value"; return false;
    }
    if (!jget_uint(obj, "timestamp", r.timestamp)) { why = "timestamp"; return false; }
    if (!jget_uint(obj, "epoch", r.epoch)) { why = "epoch"; return false; }
    std::string sp;
    if (!jget_str(obj, "split", sp) || !split_from_name(sp, r.split)) { why = "split"; return false; }
    std::string ro;
    if (!jget_str(obj, "role", ro) || !role_from_name(ro, r.role)) { why = "role"; return false; }

    const JVal * rj = nullptr;
    if (!jget_obj(obj, "rights", rj)) { why = "rights"; return false; }
    std::string basis;
    if (!jget_str(*rj, "basis", basis) || !rights_basis_from_name(basis, r.rights.basis)) {
        why = "rights.basis"; return false;
    }
    if (!jget_bool(*rj, "owner_authorized", r.rights.owner_authorized)) { why = "rights.owner_authorized"; return false; }
    if (!jget_bool(*rj, "exportable", r.rights.exportable)) { why = "rights.exportable"; return false; }
    if (!jget_bool(*rj, "quarantined", r.rights.quarantined)) { why = "rights.quarantined"; return false; }
    if (!jget_str(*rj, "quarantine_reason", r.rights.quarantine_reason)) { why = "rights.quarantine_reason"; return false; }

    const JVal * pj = nullptr;
    if (!jget_obj(obj, "privacy", pj)) { why = "privacy"; return false; }
    if (!jget_bool(*pj, "contains_personal_data", r.privacy.contains_personal_data)) { why = "privacy.personal"; return false; }
    if (!jget_bool(*pj, "contains_secret_material", r.privacy.contains_secret_material)) { why = "privacy.secret"; return false; }
    if (!jget_bool(*pj, "synthetic_only", r.privacy.synthetic_only)) { why = "privacy.synthetic"; return false; }

    if (!jget_str(obj, "failure_detail_ref", r.failure_detail_ref)) { why = "failure_detail_ref"; return false; }
    std::uint64_t rc = 0;
    if (!jget_uint(obj, "redaction_count", rc) || rc > 0xffffffffu) { why = "redaction_count"; return false; }
    r.redaction_count = static_cast<std::uint32_t>(rc);

    const JVal * ev = nullptr;
    if (!jget_array(obj, "evidence", ev) || !decode_evidence_array(*ev, r.evidence)) {
        why = "evidence"; return false;
    }
    const JVal * cit = nullptr;
    if (!jget_array(obj, "citations", cit) || !decode_evidence_array(*cit, r.citations)) {
        why = "citations"; return false;
    }
    const JVal * red = nullptr;
    if (!jget_array(obj, "redaction_hashes", red)) { why = "redaction_hashes"; return false; }
    r.redaction_hashes.clear();
    for (const auto & item : red->a) {
        if (item.type != JVal::Type::String || !is_hex64(item.s)) { why = "redaction_hash"; return false; }
        r.redaction_hashes.push_back(lower_sha(item.s));
    }
    return true;
}

std::string envelope_json(const StoredRecord & r) {
    JVal env = JVal::make_object();
    env.set("seq", JVal::make_uint(r.seq));
    env.set("prev", JVal::make_str(r.prev_hash));
    env.set("content", JVal::make_str(r.content_hash));
    env.set("hash", JVal::make_str(r.record_hash));
    JVal rec;
    JsonParser parser(r.canonical_json);
    if (parser.parse(rec)) {
        env.set("record", std::move(rec));
    } else {
        env.set("record", JVal::make_str(r.canonical_json));
    }
    return json_encode(env);
}

void sanitize_text(std::string & s, std::uint32_t & count,
                   std::vector<std::string> & hashes) {
    if (s.empty()) return;
    const RedactionResult res = redact_string(s);
    if (!res.had_secret()) return;
    s = res.text;
    count += res.redacted_count;
    for (const auto & f : res.findings) hashes.push_back(f.span_sha256);
}

bool compare_split_sets(const std::set<int> & splits, Split candidate) noexcept {
    if (splits.empty()) return true;
    for (int s : splits) {
        if (s != static_cast<int>(candidate)) return false;
    }
    return true;
}

std::string split_set_text(const std::set<int> & splits) {
    std::string out;
    for (int s : splits) {
        if (!out.empty()) out.push_back('+');
        out += split_name(static_cast<Split>(s));
    }
    return out;
}

bool pair_eligible_record(const StoredRecord & r, bool success) noexcept {
    if (success) {
        if (r.outcome_status != OutcomeStatus::VerifiedSuccess) return false;
        if (r.failure_class != FailureClass::None) return false;
    } else {
        if (r.outcome_status != OutcomeStatus::VerifiedFailure) return false;
        if (r.failure_class == FailureClass::None) return false;
    }
    if (!r.verifier_verified) return false;
    if (r.producer_id.empty() || r.judge_id.empty() || r.producer_id == r.judge_id) return false;
    if (r.evidence.empty()) return false;
    for (const auto & e : r.evidence) {
        if (!e.verified) return false;
        if (e.id.empty() || e.content_sha256.empty()) return false;
    }
    return true;
}

JVal pair_record_side(const StoredRecord & r) {
    JVal o = JVal::make_object();
    o.set("record_hash", JVal::make_str(r.record_hash));
    o.set("content_hash", JVal::make_str(r.content_hash));
    o.set("response_hash", JVal::make_str(r.response_hash));
    o.set("judge_id", JVal::make_str(r.judge_id));
    o.set("verifier_ref", JVal::make_str(r.verifier_ref));
    std::vector<std::string> ev;
    for (const auto & e : r.evidence) ev.push_back(e.content_sha256);
    std::sort(ev.begin(), ev.end());
    ev.erase(std::unique(ev.begin(), ev.end()), ev.end());
    JVal arr = JVal::make_array();
    for (const auto & h : ev) arr.a.push_back(JVal::make_str(h));
    o.set("evidence_sha256", std::move(arr));
    return o;
}

std::string curriculum_score(std::uint64_t seed, const std::string & pair_hash) {
    return sha256_hex(std::to_string(seed) + ":" + pair_hash);
}

std::string fail(std::string * detail, const std::string & reason) {
    if (detail) *detail = reason;
    return reason;
}

} // namespace

// -----------------------------------------------------------------------------
// Public utility definitions
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) { return sha256_raw_hex(data); }

bool is_sha256_hex(std::string_view value) noexcept { return is_hex64(value); }

std::string no_data(std::string_view reason) {
    return "NODATA:" + std::string(reason);
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::NoData: return "nodata";
        case Status::Invalid: return "invalid";
        case Status::Rejected: return "rejected";
        case Status::Duplicate: return "duplicate";
        case Status::Contaminated: return "contaminated";
        case Status::Tampered: return "tampered";
        case Status::NotFound: return "notfound";
        case Status::IoError: return "ioerror";
        case Status::UnsupportedVersion: return "unsupported-version";
    }
    return "unknown";
}

bool status_ok(Status status) noexcept { return status == Status::Ok; }

const char * outcome_status_name(OutcomeStatus status) noexcept {
    switch (status) {
        case OutcomeStatus::Missing: return "NODATA:missing-outcome";
        case OutcomeStatus::Unverified: return "unverified";
        case OutcomeStatus::VerifiedSuccess: return "verified-success";
        case OutcomeStatus::VerifiedFailure: return "verified-failure";
    }
    return "NODATA:missing-outcome";
}

const char * failure_class_name(FailureClass failure_class) noexcept {
    switch (failure_class) {
        case FailureClass::None: return "none";
        case FailureClass::WrongAnswer: return "wrong-answer";
        case FailureClass::Timeout: return "timeout";
        case FailureClass::ToolError: return "tool-error";
        case FailureClass::ParseError: return "parse-error";
        case FailureClass::SafetyBlocked: return "safety-blocked";
        case FailureClass::ResourceLimit: return "resource-limit";
        case FailureClass::Unknown: return "unknown";
    }
    return "unknown";
}

const char * evidence_kind_name(EvidenceKind kind) noexcept {
    switch (kind) {
        case EvidenceKind::SourceSpan: return "source-span";
        case EvidenceKind::TestOutput: return "test-output";
        case EvidenceKind::VerifierLog: return "verifier-log";
        case EvidenceKind::Citation: return "citation";
        case EvidenceKind::Other: return "other";
    }
    return "other";
}

const char * split_name(Split split) noexcept {
    switch (split) {
        case Split::Train: return "train";
        case Split::Eval: return "eval";
        case Split::Test: return "test";
        case Split::Unknown: return "unknown";
    }
    return "unknown";
}

const char * role_name(Role role) noexcept {
    return role == Role::Control ? "control" : "normal";
}

const char * rights_basis_name(RightsBasis basis) noexcept {
    switch (basis) {
        case RightsBasis::Unknown: return "unknown";
        case RightsBasis::OwnerAuthorized: return "owner-authorized";
        case RightsBasis::PublicDomain: return "public-domain";
        case RightsBasis::Permissive: return "permissive";
        case RightsBasis::Proprietary: return "proprietary";
        case RightsBasis::NoLicense: return "no-license";
        case RightsBasis::Quarantined: return "quarantined";
    }
    return "unknown";
}

bool rights_exportable(const RightsFlags & rights) noexcept {
    if (rights.quarantined || !rights.exportable) return false;
    if (rights.basis == RightsBasis::Quarantined) return false;
    if (rights.basis == RightsBasis::OwnerAuthorized) return rights.owner_authorized;
    return rights.basis == RightsBasis::PublicDomain || rights.basis == RightsBasis::Permissive;
}

const char * pair_type_name(PairType type) noexcept {
    return type == PairType::SuccessVsControl ? "success-vs-control" : "success-vs-failure";
}

const char * curriculum_stage_name(CurriculumStage stage) noexcept {
    switch (stage) {
        case CurriculumStage::HashShuffled: return "hash-shuffled";
        case CurriculumStage::RecentFirst: return "recent-first";
        case CurriculumStage::FailureBalanced: return "failure-balanced";
    }
    return "hash-shuffled";
}

RedactionResult redact_string(std::string_view input) {
    RedactionResult out;
    const std::string in(input);
    const std::vector<Match> matches = scan_secrets(in);
    if (matches.empty()) {
        out.text = in;
        return out;
    }
    std::string text;
    text.reserve(in.size());
    std::size_t cursor = 0;
    for (const Match & m : matches) {
        if (m.start > cursor) text.append(in, cursor, m.start - cursor);
        const std::string secret = in.substr(m.start, m.length);
        SecretFinding finding;
        finding.offset = static_cast<std::uint32_t>(m.start);
        finding.length = static_cast<std::uint32_t>(m.length);
        finding.span_sha256 = sha256_hex(secret);
        finding.kind = m.kind;
        out.findings.push_back(std::move(finding));
        text += "[REDACTED]";
        cursor = m.start + m.length;
    }
    if (cursor < in.size()) text.append(in, cursor, in.size() - cursor);
    out.text = std::move(text);
    out.redacted_count = static_cast<std::uint32_t>(out.findings.size());
    return out;
}

// -----------------------------------------------------------------------------
// ExperienceStore
// -----------------------------------------------------------------------------

ExperienceStore::ExperienceStore() : config_() { reset_all(); }

ExperienceStore::ExperienceStore(StoreConfig config) : config_(config) { reset_all(); }

void ExperienceStore::reset_all() {
    path_.clear();
    file_exists_ = false;
    base_hash_ = genesis_hash();
    base_seq_ = 0;
    evicted_count_ = 0;
    revision_ = 0;
    records_.clear();
    exact_pairs_.clear();
    request_splits_.clear();
    task_splits_.clear();
}

void ExperienceStore::rebuild_index() {
    exact_pairs_.clear();
    request_splits_.clear();
    task_splits_.clear();
    for (const auto & r : records_) {
        exact_pairs_.insert(r.request_hash + "|" + r.response_hash);
        request_splits_[r.request_hash].insert(static_cast<int>(r.split));
        task_splits_[r.task_id].insert(static_cast<int>(r.split));
    }
}

std::string ExperienceStore::header_json() const {
    JVal h = JVal::make_object();
    h.set("format", JVal::make_str("cyber_llama.experience_store"));
    h.set("schema", JVal::make_uint(kExperienceStoreSchema));
    h.set("version", JVal::make_uint(config_.store_version));
    h.set("revision", JVal::make_uint(revision_));
    h.set("base_seq", JVal::make_uint(base_seq_));
    h.set("base_hash", JVal::make_str(base_hash_));
    h.set("evicted", JVal::make_uint(evicted_count_));
    return json_encode(h);
}

Status ExperienceStore::write_full(std::string * detail) const {
    if (path_.empty()) return Status::Ok;
    std::string content = header_json();
    content.push_back('\n');
    for (const auto & r : records_) {
        content += envelope_json(r);
        content.push_back('\n');
    }
    const std::string tmp = path_ + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out.good()) {
            fail(detail, no_data("io-error:open-temp"));
            return Status::IoError;
        }
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        out.flush();
        if (!out.good()) {
            fail(detail, no_data("io-error:write-temp"));
            return Status::IoError;
        }
    }
    if (std::rename(tmp.c_str(), path_.c_str()) != 0) {
        std::remove(tmp.c_str());
        fail(detail, no_data("io-error:rename"));
        return Status::IoError;
    }
    return Status::Ok;
}

Status ExperienceStore::append_line(const std::string & line, std::string * detail) const {
    if (path_.empty()) return Status::Ok;
    std::ofstream out(path_, std::ios::binary | std::ios::app);
    if (!out.good()) {
        fail(detail, no_data("io-error:open-append"));
        return Status::IoError;
    }
    out.write(line.data(), static_cast<std::streamsize>(line.size()));
    out.put('\n');
    out.flush();
    if (!out.good()) {
        fail(detail, no_data("io-error:write-append"));
        return Status::IoError;
    }
    return Status::Ok;
}

Status ExperienceStore::load_file(std::string * detail) {
    std::ifstream in(path_, std::ios::binary);
    if (!in.good()) {
        file_exists_ = false;
        return Status::Ok; // new store
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
    }
    if (lines.empty()) {
        fail(detail, no_data("tampered:missing-header"));
        return Status::Tampered;
    }
    JVal header;
    {
        JsonParser hp(lines[0]);
        if (!hp.parse(header) || header.type != JVal::Type::Object) {
            fail(detail, no_data("tampered:malformed-header"));
            return Status::Tampered;
        }
    }
    std::string format;
    std::uint64_t schema = 0, version = 0, revision = 0, base_seq = 0, evicted = 0;
    std::string base_hash;
    if (!jget_str(header, "format", format) || format != "cyber_llama.experience_store" ||
        !jget_uint(header, "schema", schema) || !jget_uint(header, "version", version) ||
        !jget_uint(header, "revision", revision) || !jget_uint(header, "base_seq", base_seq) ||
        !jget_str(header, "base_hash", base_hash) || !jget_uint(header, "evicted", evicted)) {
        fail(detail, no_data("tampered:malformed-header"));
        return Status::Tampered;
    }
    if (schema != kExperienceStoreSchema) {
        fail(detail, no_data("unsupported-schema"));
        return Status::UnsupportedVersion;
    }
    if (version != config_.store_version) {
        fail(detail, no_data("unsupported-store-version"));
        return Status::UnsupportedVersion;
    }
    if (!normalize_sha(base_hash)) {
        fail(detail, no_data("tampered:bad-base-hash"));
        return Status::Tampered;
    }

    std::uint64_t expected_seq = base_seq + 1;
    std::string expected_prev = base_hash;
    std::vector<StoredRecord> loaded;

    for (std::size_t i = 1; i < lines.size(); ++i) {
        const std::string & raw = lines[i];
        if (raw.empty()) {
            fail(detail, no_data("tampered:blank-line"));
            return Status::Tampered;
        }
        JVal env;
        JsonParser ep(raw);
        if (!ep.parse(env) || env.type != JVal::Type::Object) {
            fail(detail, no_data("tampered:malformed-envelope"));
            return Status::Tampered;
        }
        std::uint64_t seq = 0;
        std::string prev, content, hash;
        const JVal * rec = nullptr;
        if (!jget_uint(env, "seq", seq) || !jget_str(env, "prev", prev) ||
            !jget_str(env, "content", content) || !jget_str(env, "hash", hash) ||
            !jget_obj(env, "record", rec)) {
            fail(detail, no_data("tampered:malformed-envelope-fields"));
            return Status::Tampered;
        }
        if (seq != expected_seq || prev != expected_prev) {
            fail(detail, no_data("tampered:chain-link"));
            return Status::Tampered;
        }
        const std::string canonical = json_encode(*rec);
        if (sha256_hex(canonical) != content) {
            fail(detail, no_data("tampered:content-hash"));
            return Status::Tampered;
        }
        const std::string chain = sha256_hex(prev + "\n" + content + "\n" + std::to_string(seq));
        if (chain != hash) {
            fail(detail, no_data("tampered:chain-hash"));
            return Status::Tampered;
        }
        StoredRecord rec_out;
        rec_out.seq = seq;
        rec_out.prev_hash = prev;
        rec_out.content_hash = content;
        rec_out.record_hash = hash;
        rec_out.canonical_json = canonical;
        std::string why;
        if (!decode_record(*rec, rec_out, why)) {
            fail(detail, no_data("tampered:malformed-record:" + why));
            return Status::Tampered;
        }
        loaded.push_back(std::move(rec_out));
        expected_prev = hash;
        ++expected_seq;
    }

    base_hash_ = base_hash;
    base_seq_ = base_seq;
    evicted_count_ = evicted;
    revision_ = revision;
    records_ = std::move(loaded);
    file_exists_ = true;
    rebuild_index();
    return Status::Ok;
}

Status ExperienceStore::open(const std::string & path, std::string * detail) {
    reset_all();
    path_ = path;
    config_ = StoreConfig{config_.max_records, config_.store_version};
    if (path_.empty()) {
        if (detail) detail->clear();
        return Status::Ok;
    }
    const Status st = load_file(detail);
    if (st != Status::Ok) {
        reset_all();
        path_ = path;
        return st;
    }
    if (detail) detail->clear();
    return Status::Ok;
}

Status ExperienceStore::append(const TraceRecordInput & input,
                               StoredRecord * out_record,
                               std::string * detail) {
    if (detail) detail->clear();
    if (config_.store_version == 0) {
        fail(detail, no_data("unsupported-store-version"));
        return Status::UnsupportedVersion;
    }

    StoredRecord r;
    r.request_hash = input.request_hash;
    r.response_hash = input.response_hash;
    if (r.request_hash.empty()) {
        fail(detail, no_data("missing-request-hash"));
        return Status::NoData;
    }
    if (r.response_hash.empty()) {
        fail(detail, no_data("missing-response-hash"));
        return Status::NoData;
    }
    if (!normalize_sha(r.request_hash)) {
        fail(detail, no_data("invalid-request-hash"));
        return Status::Invalid;
    }
    if (!normalize_sha(r.response_hash)) {
        fail(detail, no_data("invalid-response-hash"));
        return Status::Invalid;
    }

    // Rights / privacy fail-closed before any scrubbing or indexing.
    if (input.rights.quarantined || input.rights.basis == RightsBasis::Quarantined) {
        fail(detail, no_data("quarantined"));
        return Status::Rejected;
    }
    if (!rights_exportable(input.rights)) {
        fail(detail, no_data(std::string("rights-denied:") + rights_basis_name(input.rights.basis)));
        return Status::Rejected;
    }
    if (input.privacy.contains_personal_data) {
        fail(detail, no_data("privacy-denied:personal-data"));
        return Status::Rejected;
    }
    if (input.privacy.contains_secret_material) {
        fail(detail, no_data("privacy-denied:secret-material"));
        return Status::Rejected;
    }

    r.task_id = input.task_id;
    r.producer_id = input.producer_id;
    r.judge_id = input.judge_id;
    r.outcome_status = input.outcome.status;
    r.failure_class = input.outcome.failure_class;
    r.verifier_verified = input.outcome.verifier_verified;
    r.verifier_ref = input.outcome.verifier_ref;
    r.timestamp = input.timestamp;
    r.epoch = input.epoch;
    r.split = input.split;
    r.role = input.role;
    r.rights = input.rights;
    r.privacy = input.privacy;
    r.failure_detail_ref = input.failure_detail_ref;
    r.evidence = input.evidence;
    r.citations = input.citations;

    if (r.task_id.empty()) {
        fail(detail, no_data("missing-task-id"));
        return Status::NoData;
    }
    if (r.producer_id.empty()) {
        fail(detail, no_data("missing-producer"));
        return Status::NoData;
    }
    if (r.judge_id.empty()) {
        fail(detail, no_data("missing-judge"));
        return Status::NoData;
    }
    if (!outcome_status_known(r.outcome_status)) {
        fail(detail, no_data("invalid-outcome-status"));
        return Status::Invalid;
    }
    if (!failure_class_known(r.failure_class)) {
        fail(detail, no_data("invalid-failure-class"));
        return Status::Invalid;
    }

    // Scrub secret-looking text from all free-form fields; only span hashes kept.
    std::uint32_t redactions = 0;
    std::vector<std::string> redaction_hashes;
    sanitize_text(r.task_id, redactions, redaction_hashes);
    sanitize_text(r.producer_id, redactions, redaction_hashes);
    sanitize_text(r.judge_id, redactions, redaction_hashes);
    sanitize_text(r.verifier_ref, redactions, redaction_hashes);
    sanitize_text(r.failure_detail_ref, redactions, redaction_hashes);
    sanitize_text(r.rights.quarantine_reason, redactions, redaction_hashes);

    auto clean_refs = [&](std::vector<EvidenceRef> & refs, const char * label,
                          bool & malformed, bool & unverified_present) {
        for (auto & e : refs) {
            if (!evidence_kind_known(e.kind)) {
                malformed = true;
                fail(detail, no_data(std::string("invalid-evidence-kind:") + label));
                return;
            }
            if (e.id.empty()) {
                malformed = true;
                fail(detail, no_data(std::string("missing-evidence-id:") + label));
                return;
            }
            if (e.content_sha256.empty()) {
                malformed = true;
                fail(detail, no_data(std::string("missing-evidence-sha:") + label));
                return;
            }
            if (!normalize_sha(e.content_sha256)) {
                malformed = true;
                fail(detail, no_data(std::string("invalid-evidence-sha:") + label));
                return;
            }
            sanitize_text(e.id, redactions, redaction_hashes);
            sanitize_text(e.source_ref, redactions, redaction_hashes);
            if (!e.verified) unverified_present = true;
        }
    };
    bool malformed = false;
    bool unverified_evidence = false;
    clean_refs(r.evidence, "evidence", malformed, unverified_evidence);
    if (malformed) return Status::Invalid;
    clean_refs(r.citations, "citation", malformed, unverified_evidence);
    if (malformed) return Status::Invalid;

    if (r.producer_id == r.judge_id) {
        fail(detail, no_data("producer-is-judge"));
        return Status::Invalid;
    }

    const bool claims_verified = (r.outcome_status == OutcomeStatus::VerifiedSuccess ||
                                  r.outcome_status == OutcomeStatus::VerifiedFailure);
    if (claims_verified) {
        if (!r.verifier_verified) {
            fail(detail, no_data("unverified-outcome-claim"));
            return Status::Invalid;
        }
        if (r.evidence.empty()) {
            fail(detail, no_data("missing-evidence"));
            return Status::NoData;
        }
        if (unverified_evidence) {
            fail(detail, no_data("unverified-evidence"));
            return Status::NoData;
        }
        if (r.outcome_status == OutcomeStatus::VerifiedSuccess &&
            r.failure_class != FailureClass::None) {
            fail(detail, no_data("inconsistent-failure-class"));
            return Status::Invalid;
        }
        if (r.outcome_status == OutcomeStatus::VerifiedFailure &&
            r.failure_class == FailureClass::None) {
            fail(detail, no_data("missing-failure-class"));
            return Status::NoData;
        }
    } else if (r.outcome_status == OutcomeStatus::Missing &&
               r.failure_class != FailureClass::None) {
        fail(detail, no_data("inconsistent-missing-outcome"));
        return Status::Invalid;
    }

    // Dedup + cross-split contamination over the live window.
    const auto rs_it = request_splits_.find(r.request_hash);
    if (rs_it != request_splits_.end() && !compare_split_sets(rs_it->second, r.split)) {
        fail(detail, no_data("contamination:request-hash-split:" + split_set_text(rs_it->second)));
        return Status::Contaminated;
    }
    const auto ts_it = task_splits_.find(r.task_id);
    if (ts_it != task_splits_.end() && !compare_split_sets(ts_it->second, r.split)) {
        fail(detail, no_data("contamination:task-id-split:" + split_set_text(ts_it->second)));
        return Status::Contaminated;
    }
    const std::string exact_key = r.request_hash + "|" + r.response_hash;
    if (exact_pairs_.count(exact_key) != 0) {
        fail(detail, no_data("duplicate"));
        return Status::Duplicate;
    }

    r.seq = base_seq_ + static_cast<std::uint64_t>(records_.size()) + 1;
    r.prev_hash = records_.empty() ? base_hash_ : records_.back().record_hash;
    r.redaction_count = redactions;
    r.redaction_hashes = redaction_hashes;
    r.canonical_json = json_encode(record_to_json(r));
    r.content_hash = sha256_hex(r.canonical_json);
    r.record_hash = sha256_hex(r.prev_hash + "\n" + r.content_hash + "\n" + std::to_string(r.seq));

    const std::string line = envelope_json(r);
    const std::string key = r.request_hash + "|" + r.response_hash;

    records_.push_back(r);
    exact_pairs_.insert(key);
    request_splits_[r.request_hash].insert(static_cast<int>(r.split));
    task_splits_[r.task_id].insert(static_cast<int>(r.split));

    bool full_rewrite = false;
    if (config_.max_records > 0 && records_.size() > config_.max_records) {
        const std::size_t drop = records_.size() - config_.max_records;
        const StoredRecord last_evicted = records_[drop - 1];
        records_.erase(records_.begin(), records_.begin() + static_cast<std::ptrdiff_t>(drop));
        base_seq_ = last_evicted.seq;
        base_hash_ = last_evicted.record_hash;
        evicted_count_ += static_cast<std::uint64_t>(drop);
        revision_ += 1;
        rebuild_index();
        full_rewrite = true;
    }

    if (!path_.empty()) {
        Status st = Status::Ok;
        if (full_rewrite || !file_exists_) {
            st = write_full(detail);
            if (st == Status::Ok) file_exists_ = true;
        } else {
            st = append_line(line, detail);
        }
        if (st != Status::Ok) return st;
    }

    if (out_record) *out_record = records_.back();
    if (detail) detail->clear();
    return Status::Ok;
}

Checkpoint ExperienceStore::checkpoint() const {
    Checkpoint cp;
    if (records_.empty()) {
        cp.seq = base_seq_;
        cp.hash = base_hash_;
    } else {
        cp.seq = records_.back().seq;
        cp.hash = records_.back().record_hash;
    }
    return cp;
}

Status ExperienceStore::rollback(const Checkpoint & cp, std::string * detail) {
    if (detail) detail->clear();
    if (cp.seq < base_seq_) {
        fail(detail, no_data("checkpoint-evicted"));
        return Status::NotFound;
    }
    std::size_t keep = 0;
    if (cp.seq == base_seq_) {
        if (cp.hash != base_hash_) {
            fail(detail, no_data("checkpoint-mismatch"));
            return Status::Tampered;
        }
        keep = 0;
    } else {
        bool found = false;
        for (std::size_t i = 0; i < records_.size(); ++i) {
            if (records_[i].seq == cp.seq) {
                if (records_[i].record_hash != cp.hash) {
                    fail(detail, no_data("checkpoint-mismatch"));
                    return Status::Tampered;
                }
                keep = i + 1;
                found = true;
                break;
            }
        }
        if (!found) {
            fail(detail, no_data("checkpoint-not-found"));
            return Status::NotFound;
        }
    }
    if (keep == records_.size()) {
        if (detail) detail->clear();
        return Status::Ok;
    }
    records_.resize(keep);
    rebuild_index();
    revision_ += 1;
    if (!path_.empty()) {
        const Status st = write_full(detail);
        if (st != Status::Ok) return st;
        file_exists_ = true;
    }
    if (detail) detail->clear();
    return Status::Ok;
}

VerifyReport ExperienceStore::verify() const {
    VerifyReport rep;
    rep.head_seq = records_.empty() ? base_seq_ : records_.back().seq;
    rep.head_hash = records_.empty() ? base_hash_ : records_.back().record_hash;
    std::string prev = base_hash_;
    std::uint64_t expected_seq = base_seq_ + 1;
    for (const auto & r : records_) {
        JVal parsed;
        JsonParser parser(r.canonical_json);
        if (!parser.parse(parsed) || json_encode(parsed) != r.canonical_json) {
            rep.ok = false;
            rep.status = Status::Tampered;
            rep.first_bad_seq = r.seq;
            rep.detail = no_data("tampered:noncanonical-record");
            return rep;
        }
        if (r.seq != expected_seq) {
            rep.ok = false;
            rep.status = Status::Tampered;
            rep.first_bad_seq = r.seq;
            rep.detail = no_data("tampered:sequence");
            return rep;
        }
        if (r.prev_hash != prev) {
            rep.ok = false;
            rep.status = Status::Tampered;
            rep.first_bad_seq = r.seq;
            rep.detail = no_data("tampered:prev-link");
            return rep;
        }
        const std::string content = sha256_hex(r.canonical_json);
        if (content != r.content_hash) {
            rep.ok = false;
            rep.status = Status::Tampered;
            rep.first_bad_seq = r.seq;
            rep.detail = no_data("tampered:content-hash");
            return rep;
        }
        const std::string chain =
            sha256_hex(r.prev_hash + "\n" + r.content_hash + "\n" + std::to_string(r.seq));
        if (chain != r.record_hash) {
            rep.ok = false;
            rep.status = Status::Tampered;
            rep.first_bad_seq = r.seq;
            rep.detail = no_data("tampered:chain-hash");
            return rep;
        }
        prev = r.record_hash;
        ++expected_seq;
        ++rep.checked;
    }
    rep.ok = true;
    rep.status = Status::Ok;
    rep.detail.clear();
    return rep;
}

std::string ExperienceStore::state_digest() const {
    std::string content = header_json();
    content.push_back('\n');
    for (const auto & r : records_) {
        content += envelope_json(r);
        content.push_back('\n');
    }
    return sha256_hex(content);
}

// -----------------------------------------------------------------------------
// Preference pairs
// -----------------------------------------------------------------------------

Status build_preference_pairs(const ExperienceStore & store,
                              const PairConfig & config,
                              std::vector<PreferencePair> & out,
                              PairStats * stats,
                              std::string * detail) {
    out.clear();
    if (detail) detail->clear();
    PairStats local;
    const std::vector<StoredRecord> & recs = store.records();

    std::vector<const StoredRecord *> successes;
    std::vector<const StoredRecord *> failures;
    for (const auto & r : recs) {
        const bool ok_s = pair_eligible_record(r, true);
        const bool ok_f = pair_eligible_record(r, false);
        if (ok_s && r.role == Role::Normal) {
            successes.push_back(&r);
        } else if (ok_f) {
            failures.push_back(&r);
        } else {
            ++local.skipped_unverified;
        }
    }

    std::map<std::string, PreferencePair> unique;
    for (const StoredRecord * chosen : successes) {
        for (const StoredRecord * rejected : failures) {
            if (chosen->request_hash != rejected->request_hash) continue;
            if (chosen->task_id != rejected->task_id) continue;
            if (chosen->split != rejected->split) {
                ++local.skipped_contaminated;
                continue;
            }
            if (chosen->response_hash == rejected->response_hash) {
                ++local.skipped_contaminated;
                continue;
            }
            if (chosen->record_hash == rejected->record_hash) {
                ++local.skipped_contaminated;
                continue;
            }
            if (config.require_same_producer && chosen->producer_id != rejected->producer_id) {
                ++local.skipped_pairing;
                continue;
            }
            if (config.require_same_judge && chosen->judge_id != rejected->judge_id) {
                ++local.skipped_pairing;
                continue;
            }
            if (config.max_epoch_span > 0) {
                const std::uint64_t diff = chosen->epoch >= rejected->epoch
                    ? chosen->epoch - rejected->epoch
                    : rejected->epoch - chosen->epoch;
                if (diff > config.max_epoch_span) {
                    ++local.skipped_pairing;
                    continue;
                }
            }
            const bool control = (rejected->role == Role::Control);
            if (control && !config.include_controls) {
                ++local.skipped_pairing;
                continue;
            }
            ++local.candidates;

            PreferencePair p;
            p.pair_type = control ? PairType::SuccessVsControl : PairType::SuccessVsFailure;
            p.request_hash = chosen->request_hash;
            p.task_id = chosen->task_id;
            p.producer_id = chosen->producer_id;
            p.judge_id = chosen->judge_id;
            p.split = chosen->split;
            p.epoch = std::max(chosen->epoch, rejected->epoch);
            p.rejected_failure_class = rejected->failure_class;
            p.chosen_record_hash = chosen->record_hash;
            p.rejected_record_hash = rejected->record_hash;
            p.chosen_content_hash = chosen->content_hash;
            p.rejected_content_hash = rejected->content_hash;
            p.chosen_response_hash = chosen->response_hash;
            p.rejected_response_hash = rejected->response_hash;
            p.chosen_verifier_ref = chosen->verifier_ref;
            p.rejected_verifier_ref = rejected->verifier_ref;

            std::vector<std::string> ev;
            for (const auto & e : chosen->evidence) ev.push_back(e.content_sha256);
            for (const auto & e : rejected->evidence) ev.push_back(e.content_sha256);
            std::sort(ev.begin(), ev.end());
            ev.erase(std::unique(ev.begin(), ev.end()), ev.end());
            p.evidence_hashes = ev;

            JVal obj = JVal::make_object();
            obj.set("schema", JVal::make_uint(kExperienceStoreSchema));
            obj.set("pair_type", JVal::make_str(pair_type_name(p.pair_type)));
            obj.set("request_hash", JVal::make_str(p.request_hash));
            obj.set("task_id", JVal::make_str(p.task_id));
            obj.set("producer_id", JVal::make_str(p.producer_id));
            obj.set("judge_id", JVal::make_str(p.judge_id));
            obj.set("split", JVal::make_str(split_name(p.split)));
            obj.set("epoch", JVal::make_uint(p.epoch));
            obj.set("rejected_failure_class", JVal::make_str(failure_class_name(rejected->failure_class)));
            obj.set("chosen", pair_record_side(*chosen));
            obj.set("rejected", pair_record_side(*rejected));
            JVal ev_arr = JVal::make_array();
            for (const auto & h : p.evidence_hashes) ev_arr.a.push_back(JVal::make_str(h));
            obj.set("evidence_sha256", std::move(ev_arr));
            obj.set("weight_update_performed", JVal::make_bool(false));
            obj.set("weight_update_status", JVal::make_str("NODATA:weight-update-not-performed"));
            p.canonical_json = json_encode(obj);
            p.pair_hash = sha256_hex(p.canonical_json);
            p.pair_id = p.pair_hash;

            if (unique.count(p.pair_hash) != 0) {
                ++local.skipped_duplicate;
                continue;
            }
            unique.emplace(p.pair_hash, std::move(p));
        }
    }

    std::vector<PreferencePair> pairs;
    pairs.reserve(unique.size());
    for (auto & kv : unique) pairs.push_back(std::move(kv.second));
    std::sort(pairs.begin(), pairs.end(), [](const PreferencePair & a, const PreferencePair & b) {
        if (a.pair_hash != b.pair_hash) return a.pair_hash < b.pair_hash;
        return a.pair_id < b.pair_id;
    });
    if (config.max_pairs > 0 && pairs.size() > config.max_pairs) {
        pairs.resize(config.max_pairs);
    }
    local.pairs = pairs.size();
    if (stats) *stats = local;
    out = std::move(pairs);
    if (out.empty()) {
        fail(detail, no_data("no-eligible-pairs"));
        return Status::NoData;
    }
    if (detail) detail->clear();
    return Status::Ok;
}

// -----------------------------------------------------------------------------
// Deterministic curriculum and export-only training plan
// -----------------------------------------------------------------------------

Status build_curriculum(const std::vector<PreferencePair> & input,
                        const CurriculumConfig & config,
                        CurriculumBatch & out,
                        std::string * detail) {
    out = CurriculumBatch();
    out.seed = config.seed;
    out.stage = config.stage;
    if (detail) detail->clear();

    std::map<std::string, const PreferencePair *> dedup;
    for (const auto & p : input) {
        if (p.pair_hash.empty() || p.canonical_json.empty()) continue;
        if (!config.allow_control && p.pair_type == PairType::SuccessVsControl) continue;
        if (config.filter_split && p.split != config.split) continue;
        if (config.use_epoch_range) {
            if (p.epoch < config.epoch_min || p.epoch > config.epoch_max) continue;
        }
        if (dedup.count(p.pair_hash) == 0) dedup.emplace(p.pair_hash, &p);
    }
    if (dedup.empty()) {
        fail(detail, no_data("empty-curriculum"));
        return Status::NoData;
    }

    struct Scored {
        const PreferencePair * pair = nullptr;
        std::string score;
    };
    std::vector<Scored> scored;
    scored.reserve(dedup.size());
    for (const auto & kv : dedup) {
        scored.push_back(Scored{kv.second, curriculum_score(config.seed, kv.first)});
    }

    std::vector<const PreferencePair *> ordered;
    if (config.stage == CurriculumStage::HashShuffled) {
        std::sort(scored.begin(), scored.end(), [](const Scored & a, const Scored & b) {
            if (a.score != b.score) return a.score < b.score;
            return a.pair->pair_hash < b.pair->pair_hash;
        });
        for (const auto & s : scored) ordered.push_back(s.pair);
    } else if (config.stage == CurriculumStage::RecentFirst) {
        std::sort(scored.begin(), scored.end(), [](const Scored & a, const Scored & b) {
            if (a.pair->epoch != b.pair->epoch) return a.pair->epoch > b.pair->epoch;
            if (a.score != b.score) return a.score < b.score;
            return a.pair->pair_hash < b.pair->pair_hash;
        });
        for (const auto & s : scored) ordered.push_back(s.pair);
    } else {
        std::map<std::string, std::vector<Scored>> groups;
        for (const auto & s : scored) {
            groups[failure_class_name(s.pair->rejected_failure_class)].push_back(s);
        }
        for (auto & kv : groups) {
            std::sort(kv.second.begin(), kv.second.end(), [](const Scored & a, const Scored & b) {
                if (a.score != b.score) return a.score < b.score;
                return a.pair->pair_hash < b.pair->pair_hash;
            });
        }
        std::size_t max_size = 0;
        for (const auto & kv : groups) max_size = std::max(max_size, kv.second.size());
        for (std::size_t round = 0; round < max_size; ++round) {
            for (const auto & kv : groups) {
                if (round < kv.second.size()) ordered.push_back(kv.second[round].pair);
            }
        }
    }

    const std::size_t start = std::min(config.offset, ordered.size());
    std::size_t end = ordered.size();
    if (config.limit > 0) {
        end = std::min(ordered.size(), start + config.limit);
    }
    if (start >= end) {
        fail(detail, no_data("empty-curriculum"));
        return Status::NoData;
    }

    JVal obj = JVal::make_object();
    obj.set("schema", JVal::make_uint(kExperienceStoreSchema));
    obj.set("seed", JVal::make_uint(config.seed));
    obj.set("stage", JVal::make_str(curriculum_stage_name(config.stage)));
    obj.set("offset", JVal::make_uint(config.offset));
    obj.set("limit", JVal::make_uint(config.limit));
    JVal arr = JVal::make_array();
    for (std::size_t i = start; i < end; ++i) {
        out.pairs.push_back(*ordered[i]);
        arr.a.push_back(JVal::make_str(ordered[i]->pair_hash));
    }
    obj.set("pair_hashes", std::move(arr));
    obj.set("weight_update_performed", JVal::make_bool(false));
    obj.set("weight_update_status", JVal::make_str("NODATA:weight-update-not-performed"));
    out.canonical_json = json_encode(obj);
    out.batch_hash = sha256_hex(out.canonical_json);
    if (detail) detail->clear();
    return Status::Ok;
}

Status make_training_plan(const std::vector<PreferencePair> & pairs,
                          std::uint64_t seed,
                          std::uint64_t epoch,
                          TrainingPlan & out,
                          std::string * detail) {
    out = TrainingPlan();
    if (detail) detail->clear();
    if (pairs.empty()) {
        fail(detail, no_data("no-pairs"));
        return Status::NoData;
    }
    std::vector<std::string> hashes;
    hashes.reserve(pairs.size());
    for (const auto & p : pairs) {
        if (p.pair_hash.empty()) {
            fail(detail, no_data("invalid-pair"));
            return Status::Invalid;
        }
        hashes.push_back(p.pair_hash);
    }
    std::sort(hashes.begin(), hashes.end());
    hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());

    JVal obj = JVal::make_object();
    obj.set("schema", JVal::make_uint(kExperienceStoreSchema));
    obj.set("kind", JVal::make_str("cyber_llama.experience_replay.plan"));
    obj.set("seed", JVal::make_uint(seed));
    obj.set("epoch", JVal::make_uint(epoch));
    obj.set("pair_count", JVal::make_uint(hashes.size()));
    JVal arr = JVal::make_array();
    for (const auto & h : hashes) arr.a.push_back(JVal::make_str(h));
    obj.set("pair_hashes", std::move(arr));
    obj.set("weight_update_performed", JVal::make_bool(false));
    obj.set("weight_update_status", JVal::make_str("NODATA:weight-update-not-performed"));
    obj.set("note", JVal::make_str(
        "plan/export only: classical CPU preference dataset; this module does not update model weights"));

    out.schema = kExperienceStoreSchema;
    out.seed = seed;
    out.epoch = epoch;
    out.pair_count = hashes.size();
    out.weight_update_performed = false;
    out.canonical_json = json_encode(obj);
    out.plan_hash = sha256_hex(out.canonical_json);
    return Status::Ok;
}

} // namespace experience
} // namespace cyber_llama
