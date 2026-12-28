// -----------------------------------------------------------------------------
// Deterministic tool capability / authority sandbox policy (C++17, clean-room
// R163). Policy evaluation only: no OS execution, no filesystem, no network,
// no threads, no wall clock, no randomness, no llama/ggml dependency.
// All arithmetic and hashing is classical scalar CPU.
// -----------------------------------------------------------------------------

#include "cyber_llama/tool_sandbox.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace tool_sandbox {

namespace {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256.
// -----------------------------------------------------------------------------

struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t buf[64];
    std::size_t buflen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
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
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * data, std::size_t len) {
        for (std::size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
    }

    std::string final_hex() {
        const uint64_t total_bits = bitlen + static_cast<uint64_t>(buflen) * 8u;
        buf[buflen++] = 0x80u;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buflen++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffu);
        }
        transform(buf);
        static const char hex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int j = 28; j >= 0; j -= 4) {
                out.push_back(hex[(state[i] >> j) & 0xfu]);
            }
        }
        return out;
    }
};

// Length-prefixed field encoding prevents delimiter ambiguity.
void append_field(std::string & out, std::string_view value) {
    out += std::to_string(value.size());
    out.push_back(':');
    out.append(value.data(), value.size());
    out.push_back('|');
}

std::string to_dec(uint64_t value) { return std::to_string(value); }

// -----------------------------------------------------------------------------
// Small lexical helpers
// -----------------------------------------------------------------------------

bool has_control(std::string_view s) {
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u < 0x20u || u == 0x7fu) return true;
    }
    return false;
}

bool is_ascii_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }
bool is_ascii_alnum(char c) { return is_ascii_alpha(c) || is_ascii_digit(c); }

char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(ascii_lower(c));
    return out;
}

std::string upper_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
        out.push_back(c);
    }
    return out;
}

bool contains_case_insensitive(std::string_view hay, std::string_view needle) {
    if (needle.empty()) return true;
    if (hay.size() < needle.size()) return false;
    for (std::size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        bool ok = true;
        for (std::size_t j = 0; j < needle.size(); ++j) {
            if (ascii_lower(hay[i + j]) != ascii_lower(needle[j])) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (suffix.empty() || s.size() < suffix.size()) return false;
    const std::size_t off = s.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        if (ascii_lower(s[off + i]) != ascii_lower(suffix[i])) return false;
    }
    return true;
}

template <typename T>
bool vector_contains(const std::vector<T> & v, const T & value) {
    for (const T & item : v) {
        if (item == value) return true;
    }
    return false;
}

bool valid_identifier(std::string_view s) {
    if (s.empty() || s.size() > 128) return false;
    for (char c : s) {
        if (!(is_ascii_alnum(c) || c == '_' || c == '.' || c == '-' || c == ':')) {
            return false;
        }
    }
    return true;
}

bool valid_env_name(std::string_view s) {
    if (s.empty() || s.size() > 128) return false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (i == 0) {
            if (!(is_ascii_alpha(c) || c == '_')) return false;
        } else {
            if (!(is_ascii_alnum(c) || c == '_')) return false;
        }
    }
    return true;
}

bool valid_call_id(std::string_view s) {
    if (s.empty() || s.size() > 256) return false;
    return !has_control(s);
}

bool valid_task_id(std::string_view s) {
    if (s.empty() || s.size() > 128) return false;
    return !has_control(s);
}

bool secret_env_name(std::string_view name) {
    const std::string upper = upper_ascii(name);
    static const char * const tokens[] = {
        "SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL",
        "API_KEY", "APIKEY", "PRIVATE_KEY", "ACCESS_KEY", "SESSION_KEY",
    };
    for (const char * token : tokens) {
        if (contains_case_insensitive(upper, token)) return true;
    }
    return ends_with_ci(upper, "_KEY") || upper == "KEY";
}

// -----------------------------------------------------------------------------
// Lexical path canonicalization + synthetic symlink guard + path scoping
// -----------------------------------------------------------------------------

std::vector<std::string> split_components(std::string_view path) {
    std::vector<std::string> parts;
    std::string cur;
    for (char c : path) {
        if (c == '/') {
            if (!cur.empty()) {
                parts.push_back(cur);
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) parts.push_back(cur);
    return parts;
}

std::string join_stack(const std::vector<std::string> & stack) {
    if (stack.empty()) return "/";
    std::string out;
    for (const std::string & part : stack) {
        out.push_back('/');
        out += part;
    }
    return out;
}

std::string candidate_with(const std::vector<std::string> & stack,
                           const std::string & comp) {
    std::string out = join_stack(stack);
    if (out == "/") return out + comp;
    out.push_back('/');
    out += comp;
    return out;
}

const SymlinkEntry * find_symlink(const std::vector<SymlinkEntry> & symlinks,
                                 const std::string & candidate) {
    for (const SymlinkEntry & entry : symlinks) {
        if (entry.link == candidate) return &entry;
    }
    return nullptr;
}

// Resolves "." and duplicate slashes, rejects ANY ".." component as traversal,
// resolves synthetic policy symlinks with a bounded expansion count, and
// checks that symlink target components are processed too. No OS calls.
bool canonicalize_path(const std::string & raw,
                       const std::vector<SymlinkEntry> & symlinks,
                       std::string & out,
                       ReasonCode & why,
                       bool & used_symlink) {
    used_symlink = false;
    out.clear();
    if (raw.empty()) {
        why = ReasonCode::PathInvalid;
        return false;
    }
    if (has_control(raw)) {
        why = ReasonCode::PathInvalid;
        return false;
    }
    for (char c : raw) {
        if (c == '\\') {
            why = ReasonCode::PathInvalid;
            return false;
        }
    }
    if (raw.front() != '/') {
        why = ReasonCode::PathNotAbsolute;
        return false;
    }

    std::deque<std::string> queue;
    for (std::string & part : split_components(raw)) queue.push_back(part);

    std::vector<std::string> stack;
    std::size_t expansions = 0;
    while (!queue.empty()) {
        std::string comp = queue.front();
        queue.pop_front();
        if (comp.empty() || comp == ".") continue;
        if (comp.find('\\') != std::string::npos) {
            why = ReasonCode::PathInvalid;
            return false;
        }
        if (comp == "..") {
            why = ReasonCode::PathTraversal;
            return false;
        }
        const std::string candidate = candidate_with(stack, comp);
        const SymlinkEntry * link = find_symlink(symlinks, candidate);
        if (link != nullptr) {
            used_symlink = true;
            ++expansions;
            if (expansions > 16) {
                why = ReasonCode::SymlinkCycle;
                return false;
            }
            stack.clear();
            const std::vector<std::string> target_parts = split_components(link->target);
            for (auto it = target_parts.rbegin(); it != target_parts.rend(); ++it) {
                queue.push_front(*it);
            }
            continue;
        }
        stack.push_back(comp);
    }
    out = join_stack(stack);
    why = ReasonCode::Ok;
    return true;
}

bool path_within_root(const std::string & path, const std::string & root) {
    if (path.empty() || path.front() != '/') return false;
    if (root == "/") return true;
    if (path == root) return true;
    if (path.size() <= root.size()) return false;
    if (path.compare(0, root.size(), root) != 0) return false;
    return path[root.size()] == '/';
}

// -----------------------------------------------------------------------------
// Host / port / egress helpers
// -----------------------------------------------------------------------------

bool valid_host_chars(std::string_view host) {
    if (host.empty() || host.size() > 253) return false;
    if (host.front() == '.' || host.back() == '.') return false;
    if (host.front() == '-' || host.back() == '-') return false;
    bool prev_dot = false;
    for (char c : host) {
        if (c == '.') {
            if (prev_dot) return false;
            prev_dot = true;
            continue;
        }
        prev_dot = false;
        if (!(is_ascii_alnum(c) || c == '-' || c == '_')) return false;
    }
    return true;
}

bool normalize_request_host(const std::string & raw, std::string & out) {
    if (raw.empty() || raw.size() > 253 || has_control(raw)) return false;
    for (char c : raw) {
        if (c == ' ' || c == '\t' || c == '/' || c == '\\' || c == '@' ||
            c == ':' || c == '[' || c == ']' || c == '*' || c == '?') {
            return false;
        }
    }
    out = lower_ascii(raw);
    return valid_host_chars(out);
}

bool normalize_policy_host(const std::string & raw, std::string & out) {
    if (raw.empty() || raw.size() > 253 || has_control(raw)) return false;
    std::string lower = lower_ascii(raw);
    if (lower == "*") {
        out = lower;
        return true;
    }
    if (lower.size() > 2 && lower[0] == '*' && lower[1] == '.') {
        const std::string rest = lower.substr(2);
        if (!valid_host_chars(rest)) return false;
        out = lower;
        return true;
    }
    if (!normalize_request_host(lower, out)) return false;
    return out == lower;
}

bool host_matches(const std::string & policy_host, const std::string & req_host) {
    if (policy_host == "*") return true;
    if (policy_host.size() > 2 && policy_host[0] == '*' && policy_host[1] == '.') {
        const std::string suffix = policy_host.substr(1); // ".example.com"
        if (req_host.size() <= suffix.size()) return false;
        return req_host.compare(req_host.size() - suffix.size(), suffix.size(), suffix) == 0;
    }
    return policy_host == req_host;
}

// -----------------------------------------------------------------------------
// Exec / command matching
// -----------------------------------------------------------------------------

bool valid_command_chars(std::string_view s) {
    if (s.empty() || s.size() > 512 || has_control(s)) return false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') return false;
    }
    return true;
}

bool match_exec_command(const std::string & command,
                        const std::vector<std::string> & allowlist,
                        const std::vector<SymlinkEntry> & symlinks,
                        std::string & canonical_out) {
    canonical_out.clear();
    if (!valid_command_chars(command)) return false;
    std::string canon;
    if (command.front() == '/') {
        ReasonCode why = ReasonCode::ExecNotAllowed;
        bool used = false;
        if (!canonicalize_path(command, symlinks, canon, why, used)) return false;
    } else {
        if (command.find('/') != std::string::npos) return false;
        if (command == "." || command == "..") return false;
        canon = command;
    }
    const bool canon_abs = !canon.empty() && canon.front() == '/';
    for (const std::string & entry : allowlist) {
        if (entry.empty()) continue;
        if (entry.front() == '/') {
            if (canon_abs && canon == entry) {
                canonical_out = canon;
                return true;
            }
        } else {
            if (!canon_abs && canon == entry) {
                canonical_out = canon;
                return true;
            }
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Policy normalization / validation / digest
// -----------------------------------------------------------------------------

bool normalize_policy(const SandboxPolicy & in, SandboxPolicy & out, std::string & digest) {
    out = SandboxPolicy{};
    if (in.session_id.empty() || in.session_id.size() > 128 || has_control(in.session_id)) {
        return false;
    }
    out.session_id = in.session_id;

    const Limits & L = in.limits;
    if (L.max_calls == 0 || L.max_units == 0 || L.max_timeout_ticks == 0 ||
        L.max_total_ticks == 0 || L.rate_max_calls == 0 || L.rate_window_ticks == 0) {
        return false;
    }
    out.limits = L;

    for (const std::string & task : in.allowed_tasks) {
        if (!valid_task_id(task)) return false;
        if (vector_contains(out.allowed_tasks, task)) return false;
        out.allowed_tasks.push_back(task);
    }

    std::set<std::string> tool_names;
    for (const ToolSchema & tool : in.tools) {
        if (!valid_identifier(tool.name)) return false;
        if (!tool_names.insert(tool.name).second) return false;
        const uint8_t cap = static_cast<uint8_t>(tool.capability);
        if (cap > static_cast<uint8_t>(CapabilityKind::SpawnSubprocess)) return false;

        ToolSchema norm;
        norm.name = tool.name;
        norm.capability = tool.capability;
        std::set<std::string> allowed;
        for (const std::string & arg : tool.allowed_args) {
            if (!valid_identifier(arg)) return false;
            if (!allowed.insert(arg).second) return false;
            norm.allowed_args.push_back(arg);
        }
        std::set<std::string> required;
        for (const std::string & arg : tool.required_args) {
            if (!valid_identifier(arg)) return false;
            if (allowed.count(arg) == 0) return false;
            if (!required.insert(arg).second) return false;
            norm.required_args.push_back(arg);
        }
        out.tools.push_back(norm);
    }

    for (const std::string & name : in.allowed_tools) {
        if (!valid_identifier(name)) return false;
        if (tool_names.count(name) == 0) return false;
        if (vector_contains(out.allowed_tools, name)) return false;
        out.allowed_tools.push_back(name);
    }

    for (const PathGrant & grant : in.paths) {
        if (grant.kind != CapabilityKind::ReadPath &&
            grant.kind != CapabilityKind::WritePath) {
            return false;
        }
        std::string root;
        ReasonCode why = ReasonCode::PathInvalid;
        bool used = false;
        if (!canonicalize_path(grant.root, std::vector<SymlinkEntry>{}, root, why, used)) {
            return false;
        }
        PathGrant norm;
        norm.kind = grant.kind;
        norm.root = root;
        out.paths.push_back(norm);
    }

    for (const std::string & entry : in.exec_allowlist) {
        if (!valid_command_chars(entry)) return false;
        std::string norm;
        if (entry.front() == '/') {
            ReasonCode why = ReasonCode::ExecNotAllowed;
            bool used = false;
            if (!canonicalize_path(entry, std::vector<SymlinkEntry>{}, norm, why, used)) {
                return false;
            }
        } else {
            if (entry.find('/') != std::string::npos) return false;
            if (entry == "." || entry == "..") return false;
            norm = entry;
        }
        if (!vector_contains(out.exec_allowlist, norm)) {
            out.exec_allowlist.push_back(norm);
        }
    }

    for (const EgressGrant & grant : in.egress) {
        std::string host;
        if (!normalize_policy_host(grant.host, host)) return false;
        if (grant.port_min == 0 || grant.port_max == 0) return false;
        if (grant.port_min > grant.port_max) return false;
        EgressGrant norm;
        norm.host = host;
        norm.port_min = grant.port_min;
        norm.port_max = grant.port_max;
        out.egress.push_back(norm);
    }

    for (const std::string & name : in.env_allowlist) {
        if (!valid_env_name(name)) return false;
        if (!vector_contains(out.env_allowlist, name)) {
            out.env_allowlist.push_back(name);
        }
    }

    std::set<std::string> link_set;
    for (const SymlinkEntry & link : in.symlinks) {
        std::string link_path;
        std::string target_path;
        ReasonCode why = ReasonCode::PathInvalid;
        bool used = false;
        if (!canonicalize_path(link.link, std::vector<SymlinkEntry>{}, link_path, why, used)) {
            return false;
        }
        if (link_path == "/") return false;
        if (!canonicalize_path(link.target, std::vector<SymlinkEntry>{}, target_path, why, used)) {
            return false;
        }
        if (!link_set.insert(link_path).second) return false;
        SymlinkEntry norm;
        norm.link = link_path;
        norm.target = target_path;
        out.symlinks.push_back(norm);
    }

    out.allow_spawn = in.allow_spawn;

    // Canonical policy serialization for a deterministic digest.
    std::string canon;
    append_field(canon, "cyber-llama/tool-sandbox/policy-v1");
    append_field(canon, out.session_id);
    append_field(canon, to_dec(out.allowed_tasks.size()));
    for (const std::string & task : out.allowed_tasks) append_field(canon, task);
    append_field(canon, to_dec(out.allowed_tools.size()));
    for (const std::string & name : out.allowed_tools) append_field(canon, name);
    append_field(canon, to_dec(out.tools.size()));
    for (const ToolSchema & tool : out.tools) {
        append_field(canon, tool.name);
        append_field(canon, capability_name(tool.capability));
        append_field(canon, to_dec(tool.allowed_args.size()));
        for (const std::string & arg : tool.allowed_args) append_field(canon, arg);
        append_field(canon, to_dec(tool.required_args.size()));
        for (const std::string & arg : tool.required_args) append_field(canon, arg);
    }
    append_field(canon, to_dec(out.paths.size()));
    for (const PathGrant & grant : out.paths) {
        append_field(canon, capability_name(grant.kind));
        append_field(canon, grant.root);
    }
    append_field(canon, to_dec(out.exec_allowlist.size()));
    for (const std::string & entry : out.exec_allowlist) append_field(canon, entry);
    append_field(canon, to_dec(out.egress.size()));
    for (const EgressGrant & grant : out.egress) {
        append_field(canon, grant.host);
        append_field(canon, to_dec(grant.port_min));
        append_field(canon, to_dec(grant.port_max));
    }
    append_field(canon, to_dec(out.env_allowlist.size()));
    for (const std::string & name : out.env_allowlist) append_field(canon, name);
    append_field(canon, to_dec(out.symlinks.size()));
    for (const SymlinkEntry & link : out.symlinks) {
        append_field(canon, link.link);
        append_field(canon, link.target);
    }
    append_field(canon, out.allow_spawn ? "1" : "0");
    append_field(canon, to_dec(out.limits.max_calls));
    append_field(canon, to_dec(out.limits.max_units));
    append_field(canon, to_dec(out.limits.max_timeout_ticks));
    append_field(canon, to_dec(out.limits.max_total_ticks));
    append_field(canon, to_dec(out.limits.max_spawns));
    append_field(canon, to_dec(out.limits.rate_max_calls));
    append_field(canon, to_dec(out.limits.rate_window_ticks));

    digest = sha256_hex(canon);
    return true;
}

// -----------------------------------------------------------------------------
// Decision receipt + audit entry hashing
// -----------------------------------------------------------------------------

std::string compute_receipt(const Decision & d) {
    std::string payload;
    append_field(payload, "cyber-llama/tool-sandbox/receipt-v1");
    append_field(payload, d.session_id);
    append_field(payload, d.task_id);
    append_field(payload, d.tool);
    append_field(payload, d.call_id);
    append_field(payload, verdict_name(d.verdict));
    append_field(payload, reason_code_name(d.reason));
    append_field(payload, d.reason_text);
    append_field(payload, d.canonical_path);
    append_field(payload, d.policy_sha);
    append_field(payload, to_dec(d.audit_seq));
    append_field(payload, to_dec(d.logical_tick));
    return sha256_hex(payload);
}

Decision finalize_decision(Decision d) {
    d.verdict = (d.reason == ReasonCode::Ok) ? Verdict::Allow : Verdict::Deny;
    d.reason_text = reason_string(d.reason);
    d.receipt_sha = compute_receipt(d);
    return d;
}

std::string compute_entry_sha(const AuditEntry & e) {
    std::string payload;
    append_field(payload, "cyber-llama/tool-sandbox/audit-entry-v1");
    append_field(payload, to_dec(e.seq));
    append_field(payload, e.session_id);
    append_field(payload, e.task_id);
    append_field(payload, e.tool);
    append_field(payload, e.call_id);
    append_field(payload, e.verdict);
    append_field(payload, e.reason);
    append_field(payload, e.receipt_sha);
    append_field(payload, to_dec(e.logical_tick));
    append_field(payload, e.prev_sha);
    return sha256_hex(payload);
}

bool valid_reason_enum(ReasonCode reason) {
    return static_cast<uint8_t>(reason) <= static_cast<uint8_t>(ReasonCode::Cancelled);
}

bool valid_capability_enum(CapabilityKind kind) {
    return static_cast<uint8_t>(kind) <= static_cast<uint8_t>(CapabilityKind::SpawnSubprocess);
}

} // namespace

// -----------------------------------------------------------------------------
// Public helpers
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.init();
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.final_hex();
}

const char * capability_name(CapabilityKind kind) noexcept {
    switch (kind) {
        case CapabilityKind::ReadPath: return "ReadPath";
        case CapabilityKind::WritePath: return "WritePath";
        case CapabilityKind::Exec: return "Exec";
        case CapabilityKind::NetworkEgress: return "NetworkEgress";
        case CapabilityKind::EnvRead: return "EnvRead";
        case CapabilityKind::SpawnSubprocess: return "SpawnSubprocess";
    }
    return "UnknownCapability";
}

const char * verdict_name(Verdict verdict) noexcept {
    switch (verdict) {
        case Verdict::Allow: return "ALLOW";
        case Verdict::Deny: return "DENY";
    }
    return "UNKNOWN";
}

const char * reason_code_name(ReasonCode reason) noexcept {
    switch (reason) {
        case ReasonCode::Ok: return "Ok";
        case ReasonCode::DefaultDeny: return "DefaultDeny";
        case ReasonCode::InvalidRequest: return "InvalidRequest";
        case ReasonCode::UnknownSession: return "UnknownSession";
        case ReasonCode::TaskNotAllowed: return "TaskNotAllowed";
        case ReasonCode::UnknownTool: return "UnknownTool";
        case ReasonCode::ToolNotAllowed: return "ToolNotAllowed";
        case ReasonCode::UnknownArgument: return "UnknownArgument";
        case ReasonCode::MissingArgument: return "MissingArgument";
        case ReasonCode::DuplicateArgument: return "DuplicateArgument";
        case ReasonCode::ArgumentTooLarge: return "ArgumentTooLarge";
        case ReasonCode::CapabilityMismatch: return "CapabilityMismatch";
        case ReasonCode::CapabilityNotGranted: return "CapabilityNotGranted";
        case ReasonCode::PathNotAbsolute: return "PathNotAbsolute";
        case ReasonCode::PathInvalid: return "PathInvalid";
        case ReasonCode::PathTraversal: return "PathTraversal";
        case ReasonCode::SymlinkCycle: return "SymlinkCycle";
        case ReasonCode::SymlinkEscape: return "SymlinkEscape";
        case ReasonCode::PathOutsideManifest: return "PathOutsideManifest";
        case ReasonCode::ExecNotAllowed: return "ExecNotAllowed";
        case ReasonCode::EgressInvalid: return "EgressInvalid";
        case ReasonCode::EgressHostDenied: return "EgressHostDenied";
        case ReasonCode::EgressPortDenied: return "EgressPortDenied";
        case ReasonCode::EnvInvalid: return "EnvInvalid";
        case ReasonCode::EnvNotAllowed: return "EnvNotAllowed";
        case ReasonCode::SecretEnvDenied: return "SecretEnvDenied";
        case ReasonCode::SpawnDenied: return "SpawnDenied";
        case ReasonCode::LimitsUnset: return "LimitsUnset";
        case ReasonCode::TimeoutMissing: return "TimeoutMissing";
        case ReasonCode::TimeoutExceeded: return "TimeoutExceeded";
        case ReasonCode::TimeBudgetExceeded: return "TimeBudgetExceeded";
        case ReasonCode::QuotaExceeded: return "QuotaExceeded";
        case ReasonCode::RateLimited: return "RateLimited";
        case ReasonCode::Cancelled: return "Cancelled";
    }
    return "UnknownReason";
}

const char * reason_string(ReasonCode reason) noexcept {
    switch (reason) {
        case ReasonCode::Ok: return "ALLOW:within-manifest";
        case ReasonCode::DefaultDeny: return "RED:default-deny";
        case ReasonCode::InvalidRequest: return "RED:invalid-request";
        case ReasonCode::UnknownSession: return "NODATA:unknown-session";
        case ReasonCode::TaskNotAllowed: return "NODATA:task-not-allowed";
        case ReasonCode::UnknownTool: return "NODATA:unknown-tool";
        case ReasonCode::ToolNotAllowed: return "RED:tool-not-allowed";
        case ReasonCode::UnknownArgument: return "NODATA:unknown-argument";
        case ReasonCode::MissingArgument: return "NODATA:missing-argument";
        case ReasonCode::DuplicateArgument: return "RED:duplicate-argument";
        case ReasonCode::ArgumentTooLarge: return "RED:argument-too-large";
        case ReasonCode::CapabilityMismatch: return "RED:capability-mismatch";
        case ReasonCode::CapabilityNotGranted: return "RED:capability-not-granted";
        case ReasonCode::PathNotAbsolute: return "RED:path-not-absolute";
        case ReasonCode::PathInvalid: return "RED:path-invalid";
        case ReasonCode::PathTraversal: return "RED:path-traversal";
        case ReasonCode::SymlinkCycle: return "RED:symlink-cycle";
        case ReasonCode::SymlinkEscape: return "RED:symlink-escape";
        case ReasonCode::PathOutsideManifest: return "RED:path-outside-manifest";
        case ReasonCode::ExecNotAllowed: return "RED:exec-not-allowed";
        case ReasonCode::EgressInvalid: return "RED:egress-invalid";
        case ReasonCode::EgressHostDenied: return "RED:egress-host-denied";
        case ReasonCode::EgressPortDenied: return "RED:egress-port-denied";
        case ReasonCode::EnvInvalid: return "RED:env-invalid";
        case ReasonCode::EnvNotAllowed: return "RED:env-not-allowed";
        case ReasonCode::SecretEnvDenied: return "RED:secret-env-denied";
        case ReasonCode::SpawnDenied: return "RED:spawn-denied";
        case ReasonCode::LimitsUnset: return "NODATA:limits-unset";
        case ReasonCode::TimeoutMissing: return "NODATA:timeout-missing";
        case ReasonCode::TimeoutExceeded: return "RED:timeout-exceeded";
        case ReasonCode::TimeBudgetExceeded: return "RED:time-budget-exceeded";
        case ReasonCode::QuotaExceeded: return "RED:quota-exceeded";
        case ReasonCode::RateLimited: return "RED:rate-limited";
        case ReasonCode::Cancelled: return "RED:cancelled";
    }
    return "NODATA:unknown-reason";
}

bool is_red_reason(ReasonCode reason) noexcept {
    const std::string_view text = reason_string(reason);
    return text.size() >= 4 && text.compare(0, 4, "RED:") == 0;
}

bool is_nodata_reason(ReasonCode reason) noexcept {
    const std::string_view text = reason_string(reason);
    return text.size() >= 7 && text.compare(0, 7, "NODATA:") == 0;
}

std::string audit_genesis_sha() {
    return sha256_hex("cyber-llama/tool-sandbox/audit-genesis-v1");
}

bool verify_decision(const Decision & decision) {
    if (!valid_reason_enum(decision.reason)) return false;
    if (decision.reason_text != reason_string(decision.reason)) return false;
    const bool expected_allow = decision.reason == ReasonCode::Ok;
    if (expected_allow && decision.verdict != Verdict::Allow) return false;
    if (!expected_allow && decision.verdict != Verdict::Deny) return false;
    if (decision.receipt_sha.size() != 64) return false;
    return compute_receipt(decision) == decision.receipt_sha;
}

bool verify_audit_chain(const std::vector<AuditEntry> & entries) {
    std::string prev = audit_genesis_sha();
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const AuditEntry & e = entries[i];
        if (e.seq != static_cast<uint64_t>(i)) return false;
        if (e.prev_sha != prev) return false;
        if (e.verdict != "ALLOW" && e.verdict != "DENY") return false;
        if (e.reason.size() < 4) return false;
        if (e.receipt_sha.size() != 64 || e.entry_sha.size() != 64) return false;
        if (compute_entry_sha(e) != e.entry_sha) return false;
        prev = e.entry_sha;
    }
    return true;
}

// -----------------------------------------------------------------------------
// SandboxEngine
// -----------------------------------------------------------------------------

struct SandboxEngine::Impl {
    struct SessionState {
        SandboxPolicy policy;
        std::string policy_sha;
        uint64_t calls_used = 0;
        uint64_t units_used = 0;
        uint64_t spawns_used = 0;
        uint64_t tick = 0;
        uint64_t total_ticks = 0;
        uint64_t window_start = 0;
        uint64_t window_calls = 0;
        bool cancelled = false;
        std::vector<AuditEntry> audit;
    };

    std::map<std::string, SessionState> sessions;

    Decision append_decision(SessionState & state, Decision d) {
        d.verdict = (d.reason == ReasonCode::Ok) ? Verdict::Allow : Verdict::Deny;
        d.reason_text = reason_string(d.reason);
        d.audit_seq = static_cast<uint64_t>(state.audit.size());
        d.logical_tick = state.tick;
        d.receipt_sha = compute_receipt(d);

        AuditEntry entry;
        entry.seq = d.audit_seq;
        entry.session_id = d.session_id;
        entry.task_id = d.task_id;
        entry.tool = d.tool;
        entry.call_id = d.call_id;
        entry.verdict = verdict_name(d.verdict);
        entry.reason = d.reason_text;
        entry.receipt_sha = d.receipt_sha;
        entry.logical_tick = d.logical_tick;
        entry.prev_sha = state.audit.empty() ? audit_genesis_sha()
                                             : state.audit.back().entry_sha;
        entry.entry_sha = compute_entry_sha(entry);
        state.audit.push_back(entry);
        return d;
    }

    Decision evaluate(const std::string & session_id,
                      const std::string & task_id,
                      const ToolCall & call) {
        auto it = sessions.find(session_id);
        if (it == sessions.end()) {
            Decision d;
            d.session_id = session_id;
            d.task_id = task_id;
            d.tool = call.tool;
            d.call_id = call.call_id;
            d.reason = ReasonCode::UnknownSession;
            d.audit_seq = 0;
            d.logical_tick = 0;
            return finalize_decision(d);
        }
        SessionState & state = it->second;
        Decision d;
        d.session_id = session_id;
        d.task_id = task_id;
        d.tool = call.tool;
        d.call_id = call.call_id;
        d.policy_sha = state.policy_sha;

        auto deny = [&](ReasonCode why) -> Decision {
            d.reason = why;
            return append_decision(state, d);
        };

        if (state.cancelled) return deny(ReasonCode::Cancelled);
        if (!vector_contains(state.policy.allowed_tasks, task_id)) {
            return deny(ReasonCode::TaskNotAllowed);
        }
        if (!valid_call_id(call.call_id) || call.units == 0) {
            return deny(ReasonCode::InvalidRequest);
        }
        if (call.tool.empty() || !valid_identifier(call.tool)) {
            return deny(ReasonCode::UnknownTool);
        }

        const ToolSchema * schema = nullptr;
        for (const ToolSchema & candidate : state.policy.tools) {
            if (candidate.name == call.tool) {
                schema = &candidate;
                break;
            }
        }
        if (schema == nullptr) return deny(ReasonCode::UnknownTool);
        if (!vector_contains(state.policy.allowed_tools, call.tool)) {
            return deny(ReasonCode::ToolNotAllowed);
        }
        if (schema->capability != call.capability) {
            return deny(ReasonCode::CapabilityMismatch);
        }

        // Argument namespace validation before any authority check.
        std::set<std::string> seen_args;
        for (const ToolArgument & arg : call.args) {
            if (!valid_identifier(arg.name)) return deny(ReasonCode::UnknownArgument);
            if (!vector_contains(schema->allowed_args, arg.name)) {
                return deny(ReasonCode::UnknownArgument);
            }
            if (!seen_args.insert(arg.name).second) {
                return deny(ReasonCode::DuplicateArgument);
            }
            if (arg.value.size() > 4096) return deny(ReasonCode::ArgumentTooLarge);
        }
        for (const std::string & req : schema->required_args) {
            if (seen_args.count(req) == 0) return deny(ReasonCode::MissingArgument);
        }

        // Typed capability authority checks.
        switch (call.capability) {
            case CapabilityKind::ReadPath:
            case CapabilityKind::WritePath: {
                if (call.path.empty()) return deny(ReasonCode::PathInvalid);
                std::string canon;
                ReasonCode why = ReasonCode::PathInvalid;
                bool used_symlink = false;
                if (!canonicalize_path(call.path, state.policy.symlinks, canon, why,
                                       used_symlink)) {
                    return deny(why);
                }
                bool granted = false;
                for (const PathGrant & grant : state.policy.paths) {
                    if (grant.kind == call.capability &&
                        path_within_root(canon, grant.root)) {
                        granted = true;
                        break;
                    }
                }
                if (!granted) {
                    return deny(used_symlink ? ReasonCode::SymlinkEscape
                                             : ReasonCode::PathOutsideManifest);
                }
                d.canonical_path = canon;
                break;
            }
            case CapabilityKind::Exec: {
                std::string canon;
                if (!match_exec_command(call.command, state.policy.exec_allowlist,
                                        state.policy.symlinks, canon)) {
                    return deny(ReasonCode::ExecNotAllowed);
                }
                d.canonical_path = canon;
                break;
            }
            case CapabilityKind::NetworkEgress: {
                std::string host;
                if (!normalize_request_host(call.host, host) || call.port == 0) {
                    return deny(ReasonCode::EgressInvalid);
                }
                bool host_seen = false;
                bool granted = false;
                for (const EgressGrant & grant : state.policy.egress) {
                    if (!host_matches(grant.host, host)) continue;
                    host_seen = true;
                    if (call.port >= grant.port_min && call.port <= grant.port_max) {
                        granted = true;
                        break;
                    }
                }
                if (!granted) {
                    return deny(host_seen ? ReasonCode::EgressPortDenied
                                          : ReasonCode::EgressHostDenied);
                }
                break;
            }
            case CapabilityKind::EnvRead: {
                if (!valid_env_name(call.env_name)) return deny(ReasonCode::EnvInvalid);
                if (secret_env_name(call.env_name)) {
                    return deny(ReasonCode::SecretEnvDenied);
                }
                if (!vector_contains(state.policy.env_allowlist, call.env_name)) {
                    return deny(ReasonCode::EnvNotAllowed);
                }
                break;
            }
            case CapabilityKind::SpawnSubprocess: {
                if (!state.policy.allow_spawn) return deny(ReasonCode::SpawnDenied);
                std::string canon;
                if (!match_exec_command(call.command, state.policy.exec_allowlist,
                                        state.policy.symlinks, canon)) {
                    return deny(ReasonCode::ExecNotAllowed);
                }
                d.canonical_path = canon;
                break;
            }
            default:
                if (!valid_capability_enum(call.capability)) {
                    return deny(ReasonCode::CapabilityNotGranted);
                }
                return deny(ReasonCode::CapabilityNotGranted);
        }

        // Budgets, time ceiling, quota and rate window (logical ticks only).
        const Limits & L = state.policy.limits;
        if (L.max_calls == 0 || L.max_units == 0 || L.max_timeout_ticks == 0 ||
            L.max_total_ticks == 0 || L.rate_max_calls == 0 ||
            L.rate_window_ticks == 0) {
            return deny(ReasonCode::LimitsUnset);
        }
        if (call.timeout_ticks == 0) return deny(ReasonCode::TimeoutMissing);
        if (call.timeout_ticks > L.max_timeout_ticks) {
            return deny(ReasonCode::TimeoutExceeded);
        }
        if (state.total_ticks > L.max_total_ticks ||
            call.timeout_ticks > L.max_total_ticks - state.total_ticks) {
            return deny(ReasonCode::TimeBudgetExceeded);
        }
        if (state.tick > std::numeric_limits<uint64_t>::max() - call.timeout_ticks) {
            return deny(ReasonCode::QuotaExceeded);
        }

        if (state.tick >= state.window_start) {
            const uint64_t elapsed = state.tick - state.window_start;
            if (elapsed >= L.rate_window_ticks) {
                state.window_start = state.tick;
                state.window_calls = 0;
            }
        } else {
            state.window_start = state.tick;
            state.window_calls = 0;
        }

        if (state.calls_used >= L.max_calls) return deny(ReasonCode::QuotaExceeded);
        if (call.units > L.max_units || state.units_used > L.max_units - call.units) {
            return deny(ReasonCode::QuotaExceeded);
        }
        if (state.window_calls >= L.rate_max_calls) {
            return deny(ReasonCode::RateLimited);
        }
        if (call.capability == CapabilityKind::SpawnSubprocess) {
            if (L.max_spawns == 0 || state.spawns_used >= L.max_spawns) {
                return deny(ReasonCode::QuotaExceeded);
            }
        }

        // Commit charge only after every check passes.
        state.calls_used += 1;
        state.units_used += call.units;
        state.window_calls += 1;
        if (call.capability == CapabilityKind::SpawnSubprocess) {
            state.spawns_used += 1;
        }
        state.total_ticks += call.timeout_ticks;
        state.tick += call.timeout_ticks;

        d.reason = ReasonCode::Ok;
        return append_decision(state, d);
    }
};

SandboxEngine::SandboxEngine() : impl_(new Impl()) {}
SandboxEngine::~SandboxEngine() = default;
SandboxEngine::SandboxEngine(SandboxEngine &&) noexcept = default;
SandboxEngine & SandboxEngine::operator=(SandboxEngine &&) noexcept = default;

bool SandboxEngine::add_policy(const SandboxPolicy & policy) {
    if (!impl_) return false;
    SandboxPolicy normalized;
    std::string digest;
    if (!normalize_policy(policy, normalized, digest)) return false;
    if (impl_->sessions.find(normalized.session_id) != impl_->sessions.end()) {
        return false;
    }
    Impl::SessionState state;
    state.policy = std::move(normalized);
    state.policy_sha = std::move(digest);
    const std::string id = state.policy.session_id;
    impl_->sessions.emplace(id, std::move(state));
    return true;
}

bool SandboxEngine::has_session(const std::string & session_id) const {
    if (!impl_) return false;
    return impl_->sessions.find(session_id) != impl_->sessions.end();
}

Decision SandboxEngine::evaluate(const std::string & session_id,
                                 const std::string & task_id,
                                 const ToolCall & call) {
    if (!impl_) {
        Decision d;
        d.session_id = session_id;
        d.task_id = task_id;
        d.tool = call.tool;
        d.call_id = call.call_id;
        d.reason = ReasonCode::UnknownSession;
        return finalize_decision(d);
    }
    return impl_->evaluate(session_id, task_id, call);
}

bool SandboxEngine::cancel(const std::string & session_id) {
    if (!impl_) return false;
    auto it = impl_->sessions.find(session_id);
    if (it == impl_->sessions.end()) return false;
    it->second.cancelled = true;
    return true;
}

bool SandboxEngine::advance_ticks(const std::string & session_id, uint64_t ticks) {
    if (!impl_) return false;
    auto it = impl_->sessions.find(session_id);
    if (it == impl_->sessions.end()) return false;
    if (ticks > std::numeric_limits<uint64_t>::max() - it->second.tick) return false;
    it->second.tick += ticks;
    return true;
}

std::vector<AuditEntry> SandboxEngine::audit_log(const std::string & session_id) const {
    if (!impl_) return {};
    auto it = impl_->sessions.find(session_id);
    if (it == impl_->sessions.end()) return {};
    return it->second.audit;
}

bool SandboxEngine::verify_session_audit(const std::string & session_id) const {
    if (!impl_) return false;
    auto it = impl_->sessions.find(session_id);
    if (it == impl_->sessions.end()) return false;
    return verify_audit_chain(it->second.audit);
}

std::string SandboxEngine::policy_digest(const std::string & session_id) const {
    if (!impl_) return {};
    auto it = impl_->sessions.find(session_id);
    if (it == impl_->sessions.end()) return {};
    return it->second.policy_sha;
}

uint64_t SandboxEngine::current_tick(const std::string & session_id) const {
    if (!impl_) return 0;
    auto it = impl_->sessions.find(session_id);
    if (it == impl_->sessions.end()) return 0;
    return it->second.tick;
}

} // namespace tool_sandbox
} // namespace cyber_llama
