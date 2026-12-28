#include "cyber_llama/chat_template.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <set>
#include <utility>

namespace cyber_llama {
namespace chat_template {

// ---------------------------------------------------------------------------
// Public enums
// ---------------------------------------------------------------------------

Kind code_kind(Code code) {
    if (code == Code::Ok) {
        return Kind::Ok;
    }
    if (static_cast<int32_t>(code) >= 100) {
        return Kind::Red;
    }
    return Kind::NoData;
}

const char * code_name(Code code) {
    switch (code) {
        case Code::Ok: return "OK";
        case Code::NoDataMissingVariable: return "NODATA:missing-variable";
        case Code::NoDataMissingRole: return "NODATA:missing-role";
        case Code::NoDataUnsupportedRole: return "NODATA:unsupported-role";
        case Code::NoDataUnsupportedTool: return "NODATA:unsupported-tool";
        case Code::NoDataNoTemplate: return "NODATA:no-template";
        case Code::NoDataGenericFallback: return "NODATA:generic-fallback";
        case Code::NoDataEmptyMessage: return "NODATA:empty-message";
        case Code::RedMalformedTemplate: return "RED:malformed-template";
        case Code::RedMalformedMessage: return "RED:malformed-message";
        case Code::RedBudgetExceeded: return "RED:budget-exceeded";
        case Code::RedInjectionSuspected: return "RED:injection-suspected";
        case Code::RedTamper: return "RED:tamper";
        case Code::RedInvalidUtf8: return "RED:invalid-utf8";
        case Code::RedControlChar: return "RED:control-char";
        case Code::RedTooLarge: return "RED:too-large";
    }
    return "UNKNOWN";
}

const char * role_name(Role role) {
    switch (role) {
        case Role::System: return "system";
        case Role::User: return "user";
        case Role::Assistant: return "assistant";
        case Role::Tool: return "tool";
        case Role::Reasoning: return "reasoning";
        case Role::Evidence: return "evidence";
    }
    return "unknown";
}

bool parse_role(const std::string & name, Role & out) {
    for (int32_t i = 0; i <= 5; ++i) {
        const Role r = static_cast<Role>(i);
        if (name == role_name(r)) {
            out = r;
            return true;
        }
    }
    return false;
}

const char * family_name(Family family) {
    switch (family) {
        case Family::Generic: return "generic";
        case Family::ChatMl: return "chatml";
        case Family::Llama2: return "llama2";
        case Family::Llama3: return "llama3";
        case Family::Mistral: return "mistral";
        case Family::Qwen: return "qwen";
        case Family::Gemma: return "gemma";
        case Family::Phi: return "phi";
        case Family::DeepSeek: return "deepseek";
    }
    return "unknown";
}

bool parse_family(const std::string & name, Family & out) {
    for (int32_t i = 0; i <= 8; ++i) {
        const Family f = static_cast<Family>(i);
        if (name == family_name(f)) {
            out = f;
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

namespace {

// --- SHA-256 ---------------------------------------------------------------

struct Sha256 {
    uint32_t h[8];
    uint64_t total = 0;
    unsigned char buf[64];
    size_t buflen = 0;

    Sha256() {
        h[0] = 0x6a09e667u;
        h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u;
        h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu;
        h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu;
        h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32 - n));
    }

    void block(const unsigned char * p) {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) |
                   (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(p[4 * i + 2]) << 8) |
                    static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }

    void update(const void * data, size_t n) {
        const unsigned char * p = static_cast<const unsigned char *>(data);
        total += n;
        if (buflen != 0) {
            const size_t take = std::min(n, 64 - buflen);
            std::memcpy(buf + buflen, p, take);
            buflen += take;
            p += take;
            n -= take;
            if (buflen == 64) {
                block(buf);
                buflen = 0;
            }
        }
        while (n >= 64) {
            block(p);
            p += 64;
            n -= 64;
        }
        if (n != 0) {
            std::memcpy(buf, p, n);
            buflen = n;
        }
    }

    void finish(unsigned char out[32]) {
        const uint64_t bits = total * 8;
        const size_t padlen = (buflen < 56) ? (56 - buflen) : (120 - buflen);
        unsigned char pad[120];
        pad[0] = 0x80;
        for (size_t i = 1; i < padlen; ++i) {
            pad[i] = 0;
        }
        update(pad, padlen);
        unsigned char lenb[8];
        for (size_t i = 0; i < 8; ++i) {
            lenb[7 - i] = static_cast<unsigned char>(bits >> (8 * i));
        }
        update(lenb, 8);
        for (size_t i = 0; i < 8; ++i) {
            out[4 * i] = static_cast<unsigned char>(h[i] >> 24);
            out[4 * i + 1] = static_cast<unsigned char>(h[i] >> 16);
            out[4 * i + 2] = static_cast<unsigned char>(h[i] >> 8);
            out[4 * i + 3] = static_cast<unsigned char>(h[i]);
        }
    }
};

// --- UTF-8 -----------------------------------------------------------------

bool decode_utf8(const std::string & s, std::vector<uint32_t> & out) {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t extra = 0;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F;
            extra = 1;
            if (cp < 2) {
                return false;
            }
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F;
            extra = 2;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07;
            extra = 3;
        } else {
            return false;
        }
        if (i + extra >= s.size() && extra != 0) {
            return false;
        }
        for (size_t k = 1; k <= extra; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if ((extra == 1 && cp < 0x80) || (extra == 2 && cp < 0x800) ||
            (extra == 3 && cp < 0x10000)) {
            return false;
        }
        if ((cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) {
            return false;
        }
        out.push_back(cp);
        i += extra + 1;
    }
    return true;
}

enum class Script { Other, Latin, Cyrillic, Greek };

Script script_of(uint32_t cp) {
    if ((cp >= 0x41 && cp <= 0x5A) || (cp >= 0x61 && cp <= 0x7A)) {
        return Script::Latin;
    }
    if (cp >= 0x0370 && cp <= 0x03FF) {
        return Script::Greek;
    }
    if (cp >= 0x1F00 && cp <= 0x1FFF) {
        return Script::Greek;
    }
    if (cp >= 0x0400 && cp <= 0x052F) {
        return Script::Cyrillic;
    }
    if ((cp >= 0x00C0 && cp <= 0x024F) || (cp >= 0x1E00 && cp <= 0x1EFF)) {
        return Script::Latin;
    }
    return Script::Other;
}

bool mixed_confusable_script(const std::vector<uint32_t> & cps) {
    bool latin = false, cyrillic = false, greek = false;
    for (uint32_t cp : cps) {
        switch (script_of(cp)) {
            case Script::Latin: latin = true; break;
            case Script::Cyrillic: cyrillic = true; break;
            case Script::Greek: greek = true; break;
            case Script::Other: break;
        }
    }
    int families = 0;
    if (latin) ++families;
    if (cyrillic) ++families;
    if (greek) ++families;
    return families >= 2;
}

// --- string helpers --------------------------------------------------------

bool starts_with_at(const std::string & s, size_t pos, const std::string & t) {
    return !t.empty() && pos + t.size() <= s.size() &&
           std::memcmp(s.data() + pos, t.data(), t.size()) == 0;
}

std::string trim(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a])) != 0) {
        ++a;
    }
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])) != 0) {
        --b;
    }
    return s.substr(a, b - a);
}

std::vector<std::string> split_ws(const std::string & s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i])) != 0) {
            ++i;
        }
        size_t j = i;
        while (j < s.size() && std::isspace(static_cast<unsigned char>(s[j])) == 0) {
            ++j;
        }
        if (j > i) {
            out.push_back(s.substr(i, j - i));
        }
        i = j;
    }
    return out;
}

bool valid_path(const std::string & p) {
    if (p.empty() || p.size() > 128) {
        return false;
    }
    size_t start = 0;
    while (true) {
        const size_t dot = p.find('.', start);
        const std::string seg = p.substr(start, dot == std::string::npos
                                                    ? std::string::npos
                                                    : dot - start);
        if (seg.empty()) {
            return false;
        }
        const unsigned char first = static_cast<unsigned char>(seg[0]);
        if (std::isalpha(first) == 0 && seg[0] != '_') {
            return false;
        }
        for (char c : seg) {
            const unsigned char uc = static_cast<unsigned char>(c);
            if (std::isalnum(uc) == 0 && c != '_') {
                return false;
            }
        }
        if (dot == std::string::npos) {
            break;
        }
        start = dot + 1;
    }
    return true;
}

std::string root_of(const std::string & path) {
    const size_t dot = path.find('.');
    return dot == std::string::npos ? path : path.substr(0, dot);
}

// --- special-token / stop handling -----------------------------------------

char safe_sentinel(const std::vector<std::string> & stops) {
    static const char pool[] = "~^#@$%&*+";
    for (char c : pool) {
        if (c == '\0') {
            break;
        }
        bool used = false;
        for (const std::string & s : stops) {
            if (s.find(c) != std::string::npos) {
                used = true;
                break;
            }
        }
        if (!used) {
            return c;
        }
    }
    return '\0';  // deletion: always safe
}

std::string neutralize_special(const std::string & t) {
    std::string mapped;
    mapped.reserve(t.size() + 8);
    for (char c : t) {
        if (c == '<') {
            mapped += "&lt;";
        } else if (c == '>') {
            mapped += "&gt;";
        } else {
            mapped.push_back(c);
        }
    }
    if (mapped.find(t) == std::string::npos) {
        return mapped;
    }
    if (t.size() == 1) {
        static const char pool[] = "~^#@$%&*+";
        for (char c : pool) {
            if (c == '\0') {
                break;
            }
            if (c != t[0]) {
                return std::string(1, c);
            }
        }
        return std::string();
    }
    static const char * hex = "0123456789abcdef";
    const unsigned char first = static_cast<unsigned char>(t[0]);
    std::string r = "\\x";
    r.push_back(hex[first >> 4]);
    r.push_back(hex[first & 0x0F]);
    r.append(t, 1, std::string::npos);
    return r;
}

size_t special_match_at(const std::string & s, size_t pos,
                        const std::vector<std::string> & specials) {
    size_t best = 0;
    for (const std::string & t : specials) {
        if (starts_with_at(s, pos, t) && t.size() > best) {
            best = t.size();
        }
    }
    return best;
}

size_t generic_marker_at(const std::string & s, size_t pos) {
    if (pos + 1 >= s.size() || s[pos] != '<' || s[pos + 1] != '|') {
        return 0;
    }
    for (size_t i = pos + 2; i + 1 < s.size() && i - pos < 64; ++i) {
        if (s[i] == '\n' || s[i] == '\r') {
            return 0;
        }
        if (s[i] == '|' && s[i + 1] == '>') {
            return i + 2 - pos;
        }
    }
    return 0;
}

size_t stop_match_at(const std::string & s, size_t pos,
                     const std::vector<std::string> & stops) {
    size_t best = 0;
    for (const std::string & t : stops) {
        if (starts_with_at(s, pos, t) && t.size() > best) {
            best = t.size();
        }
    }
    return best;
}

// --- value model -----------------------------------------------------------

struct Value {
    enum class Type { String, Bool, List, Object };
    Type type = Type::String;
    std::string str;
    bool boolean = false;
    std::vector<Value> list;
    std::vector<std::pair<std::string, Value>> obj;
};

Value make_string(std::string s) {
    Value v;
    v.type = Value::Type::String;
    v.str = std::move(s);
    return v;
}

Value make_bool(bool b) {
    Value v;
    v.type = Value::Type::Bool;
    v.boolean = b;
    return v;
}

Value make_list() {
    Value v;
    v.type = Value::Type::List;
    return v;
}

Value make_object() {
    Value v;
    v.type = Value::Type::Object;
    return v;
}

void obj_add(Value & o, std::string key, Value v) {
    o.obj.emplace_back(std::move(key), std::move(v));
}

struct Scope {
    std::string name;
    Value value;
};

struct EvalContext {
    Value root;
    std::vector<Scope> scopes;
};

const Value * resolve_path(const EvalContext & ctx, const std::string & path) {
    if (path.empty()) {
        return nullptr;
    }
    std::vector<std::string> segs;
    size_t start = 0;
    while (true) {
        const size_t dot = path.find('.', start);
        segs.push_back(path.substr(start, dot == std::string::npos
                                              ? std::string::npos
                                              : dot - start));
        if (dot == std::string::npos) {
            break;
        }
        start = dot + 1;
    }

    const Value * v = nullptr;
    size_t next = 0;
    for (size_t i = ctx.scopes.size(); i-- > 0;) {
        if (ctx.scopes[i].name == segs[0]) {
            v = &ctx.scopes[i].value;
            next = 1;
            break;
        }
    }
    if (v == nullptr && ctx.root.type == Value::Type::Object) {
        for (const auto & kv : ctx.root.obj) {
            if (kv.first == segs[0]) {
                v = &kv.second;
                next = 1;
                break;
            }
        }
    }
    for (size_t i = next; v != nullptr && i < segs.size(); ++i) {
        if (v->type != Value::Type::Object) {
            return nullptr;
        }
        const Value * found = nullptr;
        for (const auto & kv : v->obj) {
            if (kv.first == segs[i]) {
                found = &kv.second;
                break;
            }
        }
        v = found;
    }
    return v;
}

bool truthy(const Value & v) {
    switch (v.type) {
        case Value::Type::Bool: return v.boolean;
        case Value::Type::String: return !v.str.empty();
        case Value::Type::List: return !v.list.empty();
        case Value::Type::Object: return true;
    }
    return false;
}

// --- grammar parser --------------------------------------------------------

struct Parser {
    const std::string & src;
    size_t pos = 0;
    size_t depth = 0;
};

Code malformed(std::string * detail, const char * why) {
    if (detail != nullptr && detail->empty()) {
        *detail = why;
    }
    return Code::RedMalformedTemplate;
}

Code parse_block(Parser & p, std::vector<Node> & out,
                 const std::vector<std::string> & stops, std::string & hit,
                 std::string * detail) {
    while (p.pos < p.src.size()) {
        size_t next = std::string::npos;
        for (const char * open : {"{{", "{%", "{#"}) {
            const size_t at = p.src.find(open, p.pos);
            if (at != std::string::npos && (next == std::string::npos || at < next)) {
                next = at;
            }
        }
        if (next == std::string::npos) {
            Node n;
            n.kind = NodeKind::Text;
            n.text = p.src.substr(p.pos);
            p.pos = p.src.size();
            if (!n.text.empty()) {
                out.push_back(std::move(n));
            }
            break;
        }
        if (next > p.pos) {
            Node n;
            n.kind = NodeKind::Text;
            n.text = p.src.substr(p.pos, next - p.pos);
            out.push_back(std::move(n));
            p.pos = next;
        }
        if (starts_with_at(p.src, p.pos, "{{")) {
            const size_t close = p.src.find("}}", p.pos + 2);
            if (close == std::string::npos) {
                return malformed(detail, "unclosed-variable");
            }
            const std::string expr = trim(p.src.substr(p.pos + 2, close - (p.pos + 2)));
            if (!valid_path(expr)) {
                return malformed(detail, "invalid-variable");
            }
            Node n;
            n.kind = NodeKind::Variable;
            n.path = expr;
            out.push_back(std::move(n));
            p.pos = close + 2;
        } else if (starts_with_at(p.src, p.pos, "{#")) {
            const size_t close = p.src.find("#}", p.pos + 2);
            if (close == std::string::npos) {
                return malformed(detail, "unclosed-comment");
            }
            p.pos = close + 2;
        } else {
            const size_t close = p.src.find("%}", p.pos + 2);
            if (close == std::string::npos) {
                return malformed(detail, "unclosed-tag");
            }
            const std::string tag = trim(p.src.substr(p.pos + 2, close - (p.pos + 2)));
            p.pos = close + 2;

            if (tag == "endfor" || tag == "endif" || tag == "else") {
                if (std::find(stops.begin(), stops.end(), tag) == stops.end()) {
                    return malformed(detail, "unexpected-tag");
                }
                hit = tag;
                return Code::Ok;
            }

            const std::vector<std::string> tok = split_ws(tag);
            if (!tok.empty() && tok[0] == "for") {
                if (tok.size() != 4 || tok[2] != "in" || !valid_path(tok[3]) ||
                    !valid_path(tok[1])) {
                    return malformed(detail, "invalid-for");
                }
                if (p.depth >= kMaxGrammarDepth) {
                    return malformed(detail, "nesting-too-deep");
                }
                Node n;
                n.kind = NodeKind::For;
                n.binding = tok[1];
                n.path = tok[3];
                ++p.depth;
                std::string inner;
                const Code c = parse_block(p, n.body, {"endfor"}, inner, detail);
                --p.depth;
                if (c != Code::Ok) {
                    return c;
                }
                if (inner != "endfor") {
                    return malformed(detail, "unterminated-for");
                }
                out.push_back(std::move(n));
            } else if (!tok.empty() && tok[0] == "if") {
                Node n;
                n.kind = NodeKind::If;
                size_t at = 1;
                if (at < tok.size() && tok[at] == "not") {
                    n.negate = true;
                    ++at;
                }
                if (at + 1 != tok.size() || !valid_path(tok[at])) {
                    return malformed(detail, "invalid-if");
                }
                n.path = tok[at];
                if (p.depth >= kMaxGrammarDepth) {
                    return malformed(detail, "nesting-too-deep");
                }
                ++p.depth;
                std::string inner;
                Code c = parse_block(p, n.body, {"else", "endif"}, inner, detail);
                if (c != Code::Ok) {
                    --p.depth;
                    return c;
                }
                if (inner == "else") {
                    c = parse_block(p, n.else_body, {"endif"}, inner, detail);
                    if (c != Code::Ok) {
                        --p.depth;
                        return c;
                    }
                }
                --p.depth;
                if (inner != "endif") {
                    return malformed(detail, "unterminated-if");
                }
                out.push_back(std::move(n));
            } else {
                return malformed(detail, "unknown-tag");
            }
        }
    }
    if (!stops.empty()) {
        return malformed(detail, "unterminated-block");
    }
    return Code::Ok;
}

void add_unique(std::vector<std::string> & v, const std::string & s) {
    if (std::find(v.begin(), v.end(), s) == v.end()) {
        v.push_back(s);
    }
}

void note_usage(const std::string & path, TemplateAst & ast) {
    if (path.find("tool") != std::string::npos) {
        ast.uses_tools = true;
    }
    if (path.find("reasoning") != std::string::npos ||
        path.find("evidence") != std::string::npos) {
        ast.uses_reasoning = true;
    }
}

void collect_required(const std::vector<Node> & nodes,
                      std::vector<std::string> & bound, TemplateAst & ast) {
    for (const Node & n : nodes) {
        switch (n.kind) {
            case NodeKind::Text:
                break;
            case NodeKind::Variable: {
                const std::string root = root_of(n.path);
                if (std::find(bound.begin(), bound.end(), root) == bound.end()) {
                    add_unique(ast.required_variables, root);
                }
                note_usage(n.path, ast);
                break;
            }
            case NodeKind::If: {
                const std::string root = root_of(n.path);
                if (std::find(bound.begin(), bound.end(), root) == bound.end()) {
                    add_unique(ast.required_variables, root);
                }
                note_usage(n.path, ast);
                collect_required(n.body, bound, ast);
                collect_required(n.else_body, bound, ast);
                break;
            }
            case NodeKind::For: {
                const std::string root = root_of(n.path);
                if (std::find(bound.begin(), bound.end(), root) == bound.end()) {
                    add_unique(ast.required_variables, root);
                }
                note_usage(n.path, ast);
                bound.push_back(n.binding);
                collect_required(n.body, bound, ast);
                bound.pop_back();
                break;
            }
        }
    }
}

// --- descriptor canonicalization -------------------------------------------

std::string join(const std::vector<std::string> & v, const char * sep) {
    std::string r;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0) {
            r += sep;
        }
        r += v[i];
    }
    return r;
}

std::string canonical_descriptor(const TemplateDescriptor & d) {
    std::vector<std::string> roles;
    for (Role r : d.supported_roles) {
        roles.push_back(role_name(r));
    }
    std::vector<std::string> required;
    for (Role r : d.required_roles) {
        required.push_back(role_name(r));
    }
    std::string s = "cyber-llama/chat-template/descriptor/v1\n";
    s += "name=" + d.name + "\n";
    s += "family=" + std::string(family_name(d.family)) + "\n";
    s += "source=" + d.source + "\n";
    s += "specials=" + join(d.special_tokens, ",") + "\n";
    s += "stops=" + join(d.stop_sequences, ",") + "\n";
    s += "roles=" + join(roles, ",") + "\n";
    s += "required_roles=" + join(required, ",") + "\n";
    s += std::string("tools=") + (d.supports_tools ? "1" : "0") + "\n";
    s += std::string("reasoning=") + (d.supports_reasoning ? "1" : "0") + "\n";
    s += std::string("fallback=") + (d.fallback ? "1" : "0") + "\n";
    return s;
}

bool is_hex_lower(const std::string & s, size_t len) {
    if (s.size() != len) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool has_duplicate(const std::vector<std::string> & v) {
    std::set<std::string> seen;
    for (const std::string & s : v) {
        if (!seen.insert(s).second) {
            return true;
        }
    }
    return false;
}

bool has_duplicate_roles(const std::vector<Role> & v) {
    std::set<int32_t> seen;
    for (Role r : v) {
        if (!seen.insert(static_cast<int32_t>(r)).second) {
            return true;
        }
    }
    return false;
}

Code validate_token_list(const std::vector<std::string> & v, size_t max_items) {
    if (v.size() > max_items) {
        return Code::RedTooLarge;
    }
    for (const std::string & t : v) {
        if (t.empty()) {
            return Code::RedMalformedTemplate;
        }
        if (t.size() > kMaxTokenBytes) {
            return Code::RedTooLarge;
        }
    }
    if (has_duplicate(v)) {
        return Code::RedMalformedTemplate;
    }
    return Code::Ok;
}

// --- rendering evaluation --------------------------------------------------

bool append_bounded(std::string & out, const std::string & s) {
    if (out.size() + s.size() > kMaxOutputBytes) {
        return false;
    }
    out += s;
    return true;
}

Code eval_nodes(const std::vector<Node> & nodes, EvalContext & ctx,
                std::string & out, size_t depth, std::string * detail) {
    if (depth > kMaxGrammarDepth) {
        if (detail != nullptr) {
            *detail = "eval-depth";
        }
        return Code::RedMalformedTemplate;
    }
    for (const Node & n : nodes) {
        switch (n.kind) {
            case NodeKind::Text:
                if (!append_bounded(out, n.text)) {
                    return Code::RedTooLarge;
                }
                break;
            case NodeKind::Variable: {
                const Value * v = resolve_path(ctx, n.path);
                if (v == nullptr) {
                    if (detail != nullptr) {
                        *detail = "missing-variable:" + n.path;
                    }
                    return Code::NoDataMissingVariable;
                }
                if (v->type == Value::Type::List || v->type == Value::Type::Object) {
                    if (detail != nullptr) {
                        *detail = "composite-variable:" + n.path;
                    }
                    return Code::RedMalformedTemplate;
                }
                const std::string s = v->type == Value::Type::Bool
                                          ? (v->boolean ? "true" : "false")
                                          : v->str;
                if (!append_bounded(out, s)) {
                    return Code::RedTooLarge;
                }
                break;
            }
            case NodeKind::If: {
                const Value * v = resolve_path(ctx, n.path);
                if (v == nullptr) {
                    if (detail != nullptr) {
                        *detail = "missing-variable:" + n.path;
                    }
                    return Code::NoDataMissingVariable;
                }
                bool take = truthy(*v);
                if (n.negate) {
                    take = !take;
                }
                const Code c = eval_nodes(take ? n.body : n.else_body, ctx, out,
                                          depth + 1, detail);
                if (c != Code::Ok) {
                    return c;
                }
                break;
            }
            case NodeKind::For: {
                const Value * v = resolve_path(ctx, n.path);
                if (v == nullptr) {
                    if (detail != nullptr) {
                        *detail = "missing-variable:" + n.path;
                    }
                    return Code::NoDataMissingVariable;
                }
                if (v->type != Value::Type::List) {
                    if (detail != nullptr) {
                        *detail = "loop-not-list:" + n.path;
                    }
                    return Code::RedMalformedTemplate;
                }
                const std::vector<Value> items = v->list;
                for (const Value & item : items) {
                    ctx.scopes.push_back(Scope{n.binding, item});
                    const Code c = eval_nodes(n.body, ctx, out, depth + 1, detail);
                    ctx.scopes.pop_back();
                    if (c != Code::Ok) {
                        return c;
                    }
                }
                break;
            }
        }
    }
    return Code::Ok;
}

EscapeReport escape_report_add(EscapeReport & into, const EscapeReport & from) {
    into.special_token_neutralized =
        into.special_token_neutralized || from.special_token_neutralized;
    into.stop_sequence_neutralized =
        into.stop_sequence_neutralized || from.stop_sequence_neutralized;
    into.mixed_script = into.mixed_script || from.mixed_script;
    into.special_tokens_neutralized += from.special_tokens_neutralized;
    into.stop_sequences_neutralized += from.stop_sequences_neutralized;
    into.control_escaped += from.control_escaped;
    return into;
}

Code escape_field(const std::string & input,
                  const TemplateDescriptor & d,
                  const SecurityPolicy & policy, std::string & out,
                  EscapeReport & total) {
    EscapeReport report;
    const Code c = escape_untrusted(input, d.special_tokens, d.stop_sequences,
                                    policy, out, report);
    if (c != Code::Ok) {
        return c;
    }
    escape_report_add(total, report);
    return Code::Ok;
}

Code build_root(const std::vector<Message> & messages,
                const std::vector<ToolDef> & tools,
                const TemplateDescriptor & d, const SecurityPolicy & policy,
                Value & root, EscapeReport & escape, std::string & detail) {
    root = make_object();
    Value msgs = make_list();
    bool has_system = false;
    std::string system_text;
    bool has_reasoning = false;

    for (size_t i = 0; i < messages.size(); ++i) {
        const Message & m = messages[i];
        Value mo = make_object();
        std::string content;
        Code c = escape_field(m.content, d, policy, content, escape);
        if (c != Code::Ok) {
            detail = "escape:content:" + std::to_string(i);
            return c;
        }
        std::string name;
        c = escape_field(m.name, d, policy, name, escape);
        if (c != Code::Ok) {
            detail = "escape:name:" + std::to_string(i);
            return c;
        }
        std::string tool_call_id;
        c = escape_field(m.tool_call_id, d, policy, tool_call_id, escape);
        if (c != Code::Ok) {
            detail = "escape:tool-call-id:" + std::to_string(i);
            return c;
        }

        if (m.role == Role::System && !has_system) {
            has_system = true;
            system_text = content;
        }
        if (m.role == Role::Reasoning || m.role == Role::Evidence) {
            has_reasoning = true;
        }

        obj_add(mo, "role", make_string(role_name(m.role)));
        obj_add(mo, "content", make_string(content));
        obj_add(mo, "name", make_string(name));
        obj_add(mo, "tool_call_id", make_string(tool_call_id));
        obj_add(mo, "index", make_string(std::to_string(i)));
        obj_add(mo, "has_tool_calls", make_bool(!m.tool_calls.empty()));
        obj_add(mo, "is_system", make_bool(m.role == Role::System));
        obj_add(mo, "is_user", make_bool(m.role == Role::User));
        obj_add(mo, "is_assistant", make_bool(m.role == Role::Assistant));
        obj_add(mo, "is_tool", make_bool(m.role == Role::Tool));
        obj_add(mo, "is_reasoning", make_bool(m.role == Role::Reasoning));
        obj_add(mo, "is_evidence", make_bool(m.role == Role::Evidence));

        Value tcs = make_list();
        for (const ToolCall & tc : m.tool_calls) {
            Value tco = make_object();
            std::string id, tcname, args;
            c = escape_field(tc.id, d, policy, id, escape);
            if (c == Code::Ok) {
                c = escape_field(tc.name, d, policy, tcname, escape);
            }
            if (c == Code::Ok) {
                c = escape_field(tc.arguments, d, policy, args, escape);
            }
            if (c != Code::Ok) {
                detail = "escape:tool-call:" + std::to_string(i);
                return c;
            }
            obj_add(tco, "id", make_string(id));
            obj_add(tco, "name", make_string(tcname));
            obj_add(tco, "arguments", make_string(args));
            tcs.list.push_back(std::move(tco));
        }
        obj_add(mo, "tool_calls", std::move(tcs));
        msgs.list.push_back(std::move(mo));
    }
    obj_add(root, "messages", std::move(msgs));

    Value tool_list = make_list();
    for (size_t i = 0; i < tools.size(); ++i) {
        Value to = make_object();
        std::string tname, tdesc, tparams;
        Code c = escape_field(tools[i].name, d, policy, tname, escape);
        if (c == Code::Ok) {
            c = escape_field(tools[i].description, d, policy, tdesc, escape);
        }
        if (c == Code::Ok) {
            c = escape_field(tools[i].parameters, d, policy, tparams, escape);
        }
        if (c != Code::Ok) {
            detail = "escape:tool-def:" + std::to_string(i);
            return c;
        }
        obj_add(to, "name", make_string(tname));
        obj_add(to, "description", make_string(tdesc));
        obj_add(to, "parameters", make_string(tparams));
        tool_list.list.push_back(std::move(to));
    }
    obj_add(root, "tools", std::move(tool_list));
    obj_add(root, "has_tools", make_bool(!tools.empty()));
    obj_add(root, "message_count", make_string(std::to_string(messages.size())));
    obj_add(root, "has_reasoning", make_bool(has_reasoning));
    if (has_system) {
        obj_add(root, "system", make_string(system_text));
    }
    return Code::Ok;
}

std::string render_receipt(const TemplateDescriptor & d,
                           const std::vector<Role> & roles, size_t tokens,
                           const std::string & text) {
    std::string canon = "cyber-llama/chat-template/render/v1\n";
    canon += "family=" + std::string(family_name(d.family)) + "\n";
    canon += "template=" +
             (d.digest.empty() ? sha256_hex(d.source) : d.digest) + "\n";
    canon += std::string("fallback=") + (d.fallback ? "1" : "0") + "\n";
    canon += "roles=";
    for (size_t i = 0; i < roles.size(); ++i) {
        if (i != 0) {
            canon += ",";
        }
        canon += role_name(roles[i]);
    }
    canon += "\ntokens=" + std::to_string(tokens) + "\n";
    canon += "output=" + sha256_hex(text) + "\n";
    return sha256_hex(canon);
}

// --- presets ---------------------------------------------------------------

TemplateDescriptor make_preset(const char * name, Family family,
                               const char * source,
                               std::vector<std::string> specials,
                               std::vector<std::string> stops, bool tools,
                               bool reasoning) {
    TemplateDescriptor d;
    d.name = name;
    d.family = family;
    d.source = source;
    d.special_tokens = std::move(specials);
    d.stop_sequences = std::move(stops);
    d.supports_tools = tools;
    d.supports_reasoning = reasoning;
    d.fallback = family == Family::Generic;
    seal_descriptor(d);
    return d;
}

bool has_word(const std::string & haystack, const std::string & word) {
    size_t pos = 0;
    while ((pos = haystack.find(word, pos)) != std::string::npos) {
        const bool left = pos == 0 ||
                          std::isalpha(static_cast<unsigned char>(haystack[pos - 1])) == 0;
        const size_t end = pos + word.size();
        const bool right = end == haystack.size() ||
                           std::isalpha(static_cast<unsigned char>(haystack[end])) == 0;
        if (left && right) {
            return true;
        }
        pos = end;
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

std::string sha256_hex(const std::string & data) {
    Sha256 h;
    if (!data.empty()) {
        h.update(data.data(), data.size());
    }
    unsigned char out[32];
    h.finish(out);
    static const char * hex = "0123456789abcdef";
    std::string r;
    r.reserve(64);
    for (unsigned char c : out) {
        r.push_back(hex[c >> 4]);
        r.push_back(hex[c & 0x0F]);
    }
    return r;
}

Code parse_template(const std::string & source, TemplateAst & out,
                    std::string * detail) {
    out = TemplateAst{};
    if (detail != nullptr) {
        detail->clear();
    }
    if (source.size() > kMaxTemplateBytes) {
        return Code::RedTooLarge;
    }
    Parser p{source};
    std::string hit;
    const Code c = parse_block(p, out.nodes, {}, hit, detail);
    if (c != Code::Ok) {
        return c;
    }
    std::vector<std::string> bound;
    collect_required(out.nodes, bound, out);
    std::sort(out.required_variables.begin(), out.required_variables.end());
    return Code::Ok;
}

Code seal_descriptor(TemplateDescriptor & d) {
    if (d.source.empty()) {
        return Code::NoDataNoTemplate;
    }
    if (d.source.size() > kMaxTemplateBytes) {
        return Code::RedTooLarge;
    }
    if (d.name.empty()) {
        return Code::RedMalformedTemplate;
    }
    Code c = validate_token_list(d.special_tokens, kMaxSpecialTokens);
    if (c == Code::Ok) {
        c = validate_token_list(d.stop_sequences, kMaxStopSequences);
    }
    if (c != Code::Ok) {
        return c;
    }
    if (has_duplicate_roles(d.supported_roles) ||
        has_duplicate_roles(d.required_roles)) {
        return Code::RedMalformedTemplate;
    }
    if (!d.supported_roles.empty()) {
        for (Role r : d.required_roles) {
            if (std::find(d.supported_roles.begin(), d.supported_roles.end(), r) ==
                d.supported_roles.end()) {
                return Code::RedMalformedTemplate;
            }
        }
    }
    d.digest = sha256_hex(canonical_descriptor(d));
    return Code::Ok;
}

Code verify_descriptor(const TemplateDescriptor & d) {
    if (d.digest.empty()) {
        return Code::NoDataNoTemplate;
    }
    if (!is_hex_lower(d.digest, 64)) {
        return Code::RedTamper;
    }
    if (sha256_hex(canonical_descriptor(d)) != d.digest) {
        return Code::RedTamper;
    }
    return Code::Ok;
}

TemplateDescriptor preset_template(Family family) {
    switch (family) {
        case Family::ChatMl:
            return make_preset(
                "chatml", family,
                R"TPL({% for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}{% if m.has_tool_calls %}{% for c in m.tool_calls %}
<|im_start|>tool_call {{ c.name }} {{ c.arguments }}<|im_end|>{% endfor %}{% endif %}<|im_end|>
{% endfor %})TPL",
                {"<|im_start|>", "<|im_end|>"},
                {"<|im_end|>", "<|im_start|>"}, true, true);
        case Family::Llama2:
            return make_preset(
                "llama2", family,
                R"TPL({% for m in messages %}{% if m.is_system %}[INST] <<SYS>>
{{ m.content }}
<</SYS>>

{% else %}{% if m.is_user %}[INST] {{ m.content }} [/INST]{% else %}{{ m.content }}{% endif %}{% endif %}{% endfor %})TPL",
                {"[INST]", "[/INST]", "<<SYS>>", "<</SYS>>", "</s>"}, {"</s>"},
                false, false);
        case Family::Llama3:
            return make_preset(
                "llama3", family,
                R"TPL({% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>

{{ m.content }}<|eot_id|>{% endfor %})TPL",
                {"<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"},
                {"<|eot_id|>", "<|start_header_id|>"}, true, true);
        case Family::Mistral:
            return make_preset(
                "mistral", family,
                R"TPL({% for m in messages %}{% if m.is_system %}[SYSTEM]
{{ m.content }}

{% else %}{% if m.is_user %}[INST] {{ m.content }} [/INST]{% else %}{{ m.content }}{% endif %}{% endif %}{% endfor %})TPL",
                {"[INST]", "[/INST]", "</s>"}, {"</s>"}, false, false);
        case Family::Qwen:
            return make_preset(
                "qwen", family,
                R"TPL({% for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %})TPL",
                {"<|im_start|>", "<|im_end|>", "<|endoftext|>"},
                {"<|im_end|>", "<|endoftext|>"}, true, true);
        case Family::Gemma:
            return make_preset(
                "gemma", family,
                R"TPL({% for m in messages %}<start_of_turn>{{ m.role }}
{{ m.content }}<end_of_turn>
{% endfor %})TPL",
                {"<start_of_turn>", "<end_of_turn>"}, {"<end_of_turn>"}, false,
                false);
        case Family::Phi:
            return make_preset(
                "phi", family,
                R"TPL({% for m in messages %}<|{{ m.role }}|>
{{ m.content }}<|end|>
{% endfor %})TPL",
                {"<|system|>", "<|user|>", "<|assistant|>", "<|end|>"},
                {"<|end|>"}, false, false);
        case Family::DeepSeek:
            return make_preset(
                "deepseek", family,
                R"TPL({% for m in messages %}{% if m.is_system %}{{ m.content }}
{% else %}<|{{ m.role }}|>{{ m.content }}<|end_of_sentence|>
{% endif %}{% endfor %})TPL",
                {"<|begin_of_sentence|>", "<|end_of_sentence|>"},
                {"<|end_of_sentence|>"}, false, false);
        case Family::Generic:
            break;
    }
    return make_preset(
        "generic-fallback", Family::Generic,
        R"TPL({% for m in messages %}[{{ m.role }}]{% if m.name %} {{ m.name }}{% endif %}
{{ m.content }}{% if m.has_tool_calls %}{% for c in m.tool_calls %}
[tool-call {{ c.name }} {{ c.arguments }}]{% endfor %}{% endif %}

{% endfor %})TPL",
        {}, {}, true, true);
}

Family detect_family(const std::string & model_id) {
    std::string s = model_id;
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    std::string norm = s;
    for (char & c : norm) {
        if (c == '-' || c == '_') {
            c = ' ';
        }
    }
    if (norm.find("llama 3") != std::string::npos ||
        norm.find("llama3") != std::string::npos) {
        return Family::Llama3;
    }
    if (norm.find("llama 2") != std::string::npos ||
        norm.find("llama2") != std::string::npos) {
        return Family::Llama2;
    }
    if (has_word(s, "qwen")) {
        return Family::Qwen;
    }
    if (has_word(s, "mistral") || has_word(s, "mixtral")) {
        return Family::Mistral;
    }
    if (has_word(s, "gemma")) {
        return Family::Gemma;
    }
    if (has_word(s, "phi")) {
        return Family::Phi;
    }
    if (has_word(s, "deepseek")) {
        return Family::DeepSeek;
    }
    if (has_word(s, "chatml")) {
        return Family::ChatMl;
    }
    return Family::Generic;
}

ResolveResult resolve_template(const std::string & model_id,
                               bool allow_generic_fallback) {
    ResolveResult r;
    r.family = detect_family(model_id);
    if (r.family == Family::Generic) {
        r.fallback = true;
        r.descriptor = preset_template(Family::Generic);
        if (allow_generic_fallback) {
            r.code = Code::NoDataGenericFallback;
            r.detail = "generic-fallback";
        } else {
            r.code = Code::NoDataNoTemplate;
            r.detail = "unknown-model-family";
            r.descriptor = TemplateDescriptor{};
            r.fallback = false;
        }
        return r;
    }
    r.descriptor = preset_template(r.family);
    r.code = Code::Ok;
    return r;
}

size_t estimate_tokens(const std::string & text) {
    size_t tokens = 0;
    size_t run = 0;
    auto flush = [&]() {
        if (run != 0) {
            tokens += (run + 3) / 4;
            run = 0;
        }
    };
    for (char ch : text) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (std::isalnum(c) != 0 || c == '_') {
            ++run;
        } else {
            flush();
            if (std::isspace(c) == 0 && c >= 0x20 && c != 0x7F) {
                ++tokens;
            }
        }
    }
    flush();
    return tokens;
}

BudgetReport check_budget(const std::string & text, const Budget & budget) {
    BudgetReport r;
    r.bytes = text.size();
    r.estimated_tokens = estimate_tokens(text);
    r.within_bytes = r.bytes <= budget.max_bytes;
    r.within_tokens = r.estimated_tokens <= budget.max_tokens;
    return r;
}

Code escape_untrusted(const std::string & input,
                      const std::vector<std::string> & special_tokens,
                      const std::vector<std::string> & stop_sequences,
                      const SecurityPolicy & policy, std::string & out,
                      EscapeReport & report) {
    out.clear();
    report = EscapeReport{};
    if (input.size() > kMaxOutputBytes) {
        return Code::RedTooLarge;
    }
    std::vector<uint32_t> cps;
    if (!decode_utf8(input, cps)) {
        return Code::RedInvalidUtf8;
    }
    if (policy.detect_mixed_script && mixed_confusable_script(cps)) {
        report.mixed_script = true;
        if (policy.reject_mixed_script) {
            return Code::RedInjectionSuspected;
        }
    }

    // Pass 1: control characters.
    std::string s1;
    s1.reserve(input.size());
    static const char * hex = "0123456789abcdef";
    for (char ch : input) {
        const unsigned char c = static_cast<unsigned char>(ch);
        const bool control = (c < 0x20 && c != '\n' && c != '\t') || c == 0x7F;
        if (!control) {
            s1.push_back(ch);
            continue;
        }
        if (policy.reject_control_chars) {
            return Code::RedControlChar;
        }
        if (!policy.escape_control_chars) {
            s1.push_back(ch);
            continue;
        }
        s1 += "\\x";
        s1.push_back(hex[c >> 4]);
        s1.push_back(hex[c & 0x0F]);
        ++report.control_escaped;
    }

    // Pass 2: special tokens and generic <|...|> markers.
    std::string s2;
    s2.reserve(s1.size());
    size_t pos = 0;
    while (pos < s1.size()) {
        size_t len = special_match_at(s1, pos, special_tokens);
        if (len == 0) {
            len = generic_marker_at(s1, pos);
        }
        if (len == 0) {
            s2.push_back(s1[pos]);
            ++pos;
            continue;
        }
        if (policy.reject_special_tokens) {
            return Code::RedInjectionSuspected;
        }
        const std::string token = s1.substr(pos, len);
        if (policy.neutralize_special_tokens) {
            s2 += neutralize_special(token);
            ++report.special_tokens_neutralized;
            report.special_token_neutralized = true;
        } else {
            s2 += token;
        }
        pos += len;
    }

    // Pass 3: stop sequences are redacted to a sentinel absent from every stop.
    std::string s3;
    s3.reserve(s2.size());
    if (policy.neutralize_stop_sequences && !stop_sequences.empty()) {
        const char sentinel = safe_sentinel(stop_sequences);
        const std::string replacement =
            sentinel == '\0' ? std::string() : std::string(1, sentinel);
        pos = 0;
        while (pos < s2.size()) {
            const size_t len = stop_match_at(s2, pos, stop_sequences);
            if (len == 0) {
                s3.push_back(s2[pos]);
                ++pos;
                continue;
            }
            s3 += replacement;
            ++report.stop_sequences_neutralized;
            report.stop_sequence_neutralized = true;
            pos += len;
        }
    } else {
        s3 = s2;
    }

    // Final fail-closed verification: no registered token may survive.
    if (policy.neutralize_special_tokens) {
        for (const std::string & t : special_tokens) {
            if (!t.empty() && s3.find(t) != std::string::npos) {
                return Code::RedInjectionSuspected;
            }
        }
    }
    if (policy.neutralize_stop_sequences) {
        for (const std::string & t : stop_sequences) {
            if (!t.empty() && s3.find(t) != std::string::npos) {
                return Code::RedInjectionSuspected;
            }
        }
    }
    if (s3.size() > kMaxOutputBytes) {
        return Code::RedTooLarge;
    }
    out = std::move(s3);
    return Code::Ok;
}

StopMatch find_stop_sequence(const std::string & text,
                             const std::vector<std::string> & stops) {
    StopMatch m;
    for (size_t i = 0; i < stops.size(); ++i) {
        if (stops[i].empty()) {
            continue;
        }
        const size_t at = text.find(stops[i]);
        if (at == std::string::npos) {
            continue;
        }
        if (!m.found || at < m.position ||
            (at == m.position && i < m.index)) {
            m.found = true;
            m.index = i;
            m.position = at;
        }
    }
    return m;
}

Code validate(const TemplateDescriptor & descriptor, const TemplateAst & ast,
              const std::vector<Message> & messages,
              const std::vector<ToolDef> & tools, const RenderOptions & options,
              ValidationReport & report) {
    (void) options;
    report = ValidationReport{};
    report.messages = messages.size();
    report.required_variables = ast.required_variables;

    if (descriptor.source.empty()) {
        report.code = Code::NoDataNoTemplate;
        report.detail = "template-source-empty";
        return report.code;
    }
    if (descriptor.source.size() > kMaxTemplateBytes) {
        report.code = Code::RedTooLarge;
        report.detail = "template-too-large";
        return report.code;
    }
    if (messages.empty()) {
        report.code = Code::NoDataEmptyMessage;
        report.detail = "no-messages";
        return report.code;
    }
    if (messages.size() > kMaxMessages) {
        report.code = Code::RedTooLarge;
        report.detail = "too-many-messages";
        return report.code;
    }

    const auto role_supported = [&](Role r) {
        return descriptor.supported_roles.empty() ||
               std::find(descriptor.supported_roles.begin(),
                         descriptor.supported_roles.end(),
                         r) != descriptor.supported_roles.end();
    };

    bool has_tool_use = false;
    bool has_system = false;
    std::set<std::string> tool_ids;
    for (size_t i = 0; i < messages.size(); ++i) {
        const Message & m = messages[i];
        if (m.content.size() > kMaxContentBytes) {
            report.code = Code::RedTooLarge;
            report.detail = "message-too-large:" + std::to_string(i);
            return report.code;
        }
        if (m.name.size() > kMaxNameBytes) {
            report.code = Code::RedTooLarge;
            report.detail = "name-too-large:" + std::to_string(i);
            return report.code;
        }
        std::vector<uint32_t> cps;
        if (!decode_utf8(m.content, cps)) {
            report.code = Code::RedInvalidUtf8;
            report.detail = "content-utf8:" + std::to_string(i);
            return report.code;
        }
        if (!role_supported(m.role)) {
            report.code = Code::NoDataUnsupportedRole;
            report.detail = std::string("role:") + role_name(m.role);
            return report.code;
        }
        if (m.role == Role::System) {
            has_system = true;
        }
        if ((m.role == Role::Reasoning || m.role == Role::Evidence) &&
            !descriptor.supports_reasoning) {
            report.code = Code::NoDataUnsupportedRole;
            report.detail = std::string("reasoning:") + role_name(m.role);
            return report.code;
        }
        if (m.role == Role::Tool) {
            has_tool_use = true;
            if (m.tool_call_id.empty()) {
                report.code = Code::RedMalformedMessage;
                report.detail = "tool-call-id-missing:" + std::to_string(i);
                return report.code;
            }
        }
        for (const ToolCall & tc : m.tool_calls) {
            ++report.tool_calls;
            has_tool_use = true;
            if (tc.id.empty() || tc.name.empty()) {
                report.code = Code::RedMalformedMessage;
                report.detail = "tool-call-invalid:" + std::to_string(i);
                return report.code;
            }
            if (tc.arguments.size() > kMaxContentBytes) {
                report.code = Code::RedTooLarge;
                report.detail = "tool-args-too-large:" + std::to_string(i);
                return report.code;
            }
            if (!tool_ids.insert(tc.id).second) {
                report.code = Code::RedMalformedMessage;
                report.detail = "duplicate-tool-call-id";
                return report.code;
            }
        }
    }

    report.tool_defs = tools.size();
    if (tools.size() > kMaxToolDefs) {
        report.code = Code::RedTooLarge;
        report.detail = "too-many-tool-defs";
        return report.code;
    }
    std::set<std::string> tool_names;
    for (size_t i = 0; i < tools.size(); ++i) {
        if (tools[i].name.empty()) {
            report.code = Code::RedMalformedMessage;
            report.detail = "tool-def-name-missing:" + std::to_string(i);
            return report.code;
        }
        if (tools[i].name.size() > kMaxNameBytes ||
            tools[i].description.size() > kMaxContentBytes ||
            tools[i].parameters.size() > kMaxContentBytes) {
            report.code = Code::RedTooLarge;
            report.detail = "tool-def-too-large:" + std::to_string(i);
            return report.code;
        }
        if (!tool_names.insert(tools[i].name).second) {
            report.code = Code::RedMalformedMessage;
            report.detail = "duplicate-tool-def-name";
            return report.code;
        }
    }

    if (!descriptor.supports_tools && (has_tool_use || !tools.empty())) {
        report.code = Code::NoDataUnsupportedTool;
        report.detail = "tools";
        return report.code;
    }

    for (Role r : descriptor.required_roles) {
        bool present = false;
        for (const Message & m : messages) {
            if (m.role == r) {
                present = true;
                break;
            }
        }
        if (!present) {
            report.code = Code::NoDataMissingRole;
            report.detail = std::string("role:") + role_name(r);
            return report.code;
        }
    }

    for (const std::string & v : ast.required_variables) {
        if (v == "system" && !has_system) {
            report.code = Code::NoDataMissingVariable;
            report.detail = "var:system";
            return report.code;
        }
    }

    report.code = Code::Ok;
    return report.code;
}

Code render(const TemplateDescriptor & descriptor, const TemplateAst & ast,
            const std::vector<Message> & messages,
            const std::vector<ToolDef> & tools, const RenderOptions & options,
            RenderResult & result) {
    result = RenderResult{};
    result.family = descriptor.family;
    result.fallback = descriptor.fallback;
    result.template_digest = descriptor.digest;

    if (options.require_sealed_descriptor && descriptor.digest.empty()) {
        result.code = Code::NoDataNoTemplate;
        result.detail = "descriptor-unsealed";
        return result.code;
    }
    if (!descriptor.digest.empty()) {
        const Code vc = verify_descriptor(descriptor);
        if (vc != Code::Ok) {
            result.code = vc;
            result.detail = "descriptor-digest-mismatch";
            return result.code;
        }
    }

    ValidationReport vr;
    Code c = validate(descriptor, ast, messages, tools, options, vr);
    if (c != Code::Ok) {
        result.code = c;
        result.detail = vr.detail;
        return result.code;
    }

    Value root;
    std::string detail;
    c = build_root(messages, tools, descriptor, options.security, root,
                   result.escape, detail);
    if (c != Code::Ok) {
        result.code = c;
        result.detail = detail;
        return result.code;
    }

    EvalContext ctx;
    ctx.root = std::move(root);
    std::string text;
    c = eval_nodes(ast.nodes, ctx, text, 0, &detail);
    if (c != Code::Ok) {
        result.code = c;
        result.detail = detail;
        return result.code;
    }

    const BudgetReport budget = check_budget(text, options.budget);
    result.bytes = budget.bytes;
    result.estimated_tokens = budget.estimated_tokens;
    if (!budget.ok()) {
        result.code = Code::RedBudgetExceeded;
        result.detail = !budget.within_tokens ? "tokens" : "bytes";
        return result.code;
    }

    result.roles.reserve(messages.size());
    for (const Message & m : messages) {
        result.roles.push_back(m.role);
    }
    result.text = std::move(text);
    result.receipt = render_receipt(descriptor, result.roles,
                                    result.estimated_tokens, result.text);
    result.code = Code::Ok;
    return result.code;
}

Code render_model(const std::string & model_id,
                  const std::vector<Message> & messages,
                  const std::vector<ToolDef> & tools,
                  const RenderOptions & options, RenderResult & result) {
    const ResolveResult rr = resolve_template(model_id, true);
    if (rr.code != Code::Ok && rr.code != Code::NoDataGenericFallback) {
        result = RenderResult{};
        result.code = rr.code;
        result.detail = rr.detail;
        result.family = rr.family;
        return result.code;
    }
    TemplateAst ast;
    std::string detail;
    Code c = parse_template(rr.descriptor.source, ast, &detail);
    if (c != Code::Ok) {
        result = RenderResult{};
        result.code = c;
        result.detail = detail;
        result.family = rr.family;
        result.fallback = rr.fallback;
        return result.code;
    }
    return render(rr.descriptor, ast, messages, tools, options, result);
}

} // namespace chat_template
} // namespace cyber_llama
